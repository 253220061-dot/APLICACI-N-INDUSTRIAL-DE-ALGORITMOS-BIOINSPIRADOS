"""
================================================================================
UNIVERSIDAD POLITÉCNICA METROPOLITANA DE HIDALGO (UPMH)
MAESTRÍA EN INTELIGENCIA ARTIFICIAL
--------------------------------------------------------------------------------
Asignatura : Algoritmos Evolutivos
Docente    : Dr. Jaime Aguilar Ortiz
Actividad  : Actividad 09 - Aplicación Industrial de Algoritmos Bioinspirados
Título     : Optimización mediante Algoritmos Genéticos (AG) para la Selección de
             Variables Espectrales y Clasificación Litológica-Hidrotermal en
             Cartografía Geológica y Teledetección
Subtítulo  : Integración de Índices Minerales, Derivados del MDE y Control de
             Campo (Ground Truth) mediante Python y ArcGIS Pro
Autor      : Ing. Eduardo Taurino Martínez Morales
Fecha      : 08/12/2026
Módulo     : 03_generar_mapa_favorabilidad.py - Proyección espacial de pesos
             óptimos, zonificación en 5 categorías (.tif, .shp) y exportación .kml
================================================================================
"""

import json
from pathlib import Path
from xml.sax.saxutils import escape
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

import rasterio
from rasterio.crs import CRS
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import MultiPolygon, Polygon, shape


# ------------------------------------------------------------------------------
# 1. CONFIGURACIÓN DE RUTAS DE ENTRADA Y SALIDA
# ------------------------------------------------------------------------------
RUTA_RAIZ = Path(r"C:\ATLAS GEOLOGICO\Tarea 9")

RUTA_STACK = RUTA_RAIZ / "02_preprocesamiento/rasters_alineados/stack_variables_E14D54.tif"
RUTA_MASCARA = RUTA_RAIZ / "02_preprocesamiento/mascaras_exclusion/mascara_valida_E14D54.tif"
RUTA_PARAMETROS = RUTA_RAIZ / "05_resultados_reporte/tablas/parametros_optimos_AG_E14D54.json"
RUTA_GROUND_TRUTH = RUTA_RAIZ / "02_preprocesamiento/ground_truth/muestras_ground_truth_e14d54.shp"

DIR_MAPAS = RUTA_RAIZ / "04_modelos_y_mapas"
DIR_TABLAS = RUTA_RAIZ / "05_resultados_reporte/tablas"

CRS_UTM = CRS.from_epsg(32614)
CRS_WGS84 = CRS.from_epsg(4326)


# ------------------------------------------------------------------------------
# 2. EXPORTADOR NATIVO OGC KML 2.2 (SIN DEPENDENCIA DE DRIVERS EXTERNOS)
# ------------------------------------------------------------------------------
def exportar_blancos_kml(gdf_utm: gpd.GeoDataFrame, ruta_kml: Path) -> None:
    """
    Exporta polígonos de prospectividad Alta y Muy Alta a formato KML 2.2
    reproyectados a WGS 84 (EPSG:4326) para visualización 3D en Google Earth Pro.
    """
    gdf_prioritarios = gdf_utm[gdf_utm["Categoria"].isin(["Alta", "Muy Alta"])].copy()
    if gdf_prioritarios.empty:
        print("  [AVISO] No hay polígonos en categorías Alta/Muy Alta para exportar a KML.")
        return

    # Filtrar micro-polígonos menores a 0.25 ha (4 píxeles) para optimizar carga 3D
    gdf_prioritarios = gdf_prioritarios[gdf_prioritarios["Area_ha"] >= 0.25].copy()
    gdf_wgs84 = gdf_prioritarios.to_crs(CRS_WGS84)

    kml_lineas = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        "  <Document>",
        "    <name>Blancos Prioritarios de Favorabilidad Hidrotermal — Carta E14-D54</name>",
        "    <description>Modelo optimizado mediante Algoritmo Genético (UPMH)</description>",
        '    <Style id="estilo_muy_alta">',
        "      <LineStyle><color>ff0000cc</color><width>2.0</width></LineStyle>",
        "      <PolyStyle><color>880000ff</color></PolyStyle>",
        "    </Style>",
        '    <Style id="estilo_alta">',
        "      <LineStyle><color>ff0066ff</color><width>1.5</width></LineStyle>",
        "      <PolyStyle><color>770080ff</color></PolyStyle>",
        "    </Style>",
    ]

    for idx, row in gdf_wgs84.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue

        cat = str(row["Categoria"])
        estilo = "#estilo_muy_alta" if cat == "Muy Alta" else "#estilo_alta"
        area_ha = float(row["Area_ha"])
        rango_f = escape(str(row["Rango_F"]))

        poligonos = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
        for sub_idx, poly in enumerate(poligonos):
            if not isinstance(poly, Polygon):
                continue
            coords_ext = " ".join(
                f"{lon:.6f},{lat:.6f},0" for lon, lat in poly.exterior.coords
            )
            kml_lineas.extend(
                [
                    "    <Placemark>",
                    f"      <name>{escape(cat)} #{idx + 1}-{sub_idx + 1} ({area_ha:.2f} ha)</name>",
                    f"      <description>Categoría: {escape(cat)} | Rango F: {rango_f} | Área: {area_ha:.2f} ha</description>",
                    f"      <styleUrl>{estilo}</styleUrl>",
                    "      <Polygon>",
                    "        <tessellate>1</tessellate>",
                    "        <outerBoundaryIs><LinearRing><coordinates>",
                    f"          {coords_ext}",
                    "        </coordinates></LinearRing></outerBoundaryIs>",
                    "      </Polygon>",
                    "    </Placemark>",
                ]
            )

    kml_lineas.extend(["  </Document>", "</kml>"])
    ruta_kml.write_text("\n".join(kml_lineas), encoding="utf-8")


# ------------------------------------------------------------------------------
# 3. PROYECCIÓN ESPACIAL Y ZONIFICACIÓN DE PROSPECTIVIDAD
# ------------------------------------------------------------------------------
def generar_cartografia_favorabilidad() -> None:
    print("=" * 80)
    print("FASE 4: GENERACIÓN DE MAPA DE FAVORABILIDAD, SHAPEFILE Y KML (E14-D54)")
    print("=" * 80)

    for ruta in (RUTA_STACK, RUTA_MASCARA, RUTA_PARAMETROS):
        if not ruta.exists():
            raise FileNotFoundError(f"Falta archivo requerido: {ruta}")

    with open(RUTA_PARAMETROS, "r", encoding="utf-8") as f:
        params = json.load(f)

    pesos_norm = np.array(params["pesos_normalizados_finales"], dtype=np.float32)
    theta_opt = float(params["umbral_optimo_theta"])
    nombres_vars = params["variables"]

    print(f"  Umbral óptimo cargado (theta*): {theta_opt:.4f}")
    for nombre, peso in zip(nombres_vars, pesos_norm):
        if peso > 0:
            print(f"    + Variable activa: {nombre} -> Peso = {peso:.4f} ({peso*100:.2f}%)")

    with rasterio.open(RUTA_STACK) as src_stack:
        stack = src_stack.read().astype(np.float32)
        perfil = src_stack.profile.copy()
        transform = src_stack.transform

    with rasterio.open(RUTA_MASCARA) as src_masc:
        mascara_valida = src_masc.read(1) == 1

    # Cálculo del índice continuo de favorabilidad F(x) en [0, 1]
    favorabilidad = np.tensordot(pesos_norm, stack, axes=(0, 0)).astype(np.float32)
    favorabilidad = np.clip(favorabilidad, 0.0, 1.0)
    favorabilidad[~mascara_valida | ~np.isfinite(favorabilidad)] = np.nan

    DIR_MAPAS.mkdir(parents=True, exist_ok=True)
    DIR_TABLAS.mkdir(parents=True, exist_ok=True)

    # 1) Exportar ráster continuo favorabilidad_AG_E14D54.tif
    ruta_fav_tif = DIR_MAPAS / "favorabilidad_AG_E14D54.tif"
    perfil_fav = perfil.copy()
    perfil_fav.update(count=1, dtype="float32", nodata=np.nan, crs=CRS_UTM, compress="lzw")
    with rasterio.open(ruta_fav_tif, "w", **perfil_fav) as dst:
        dst.write(favorabilidad, 1)
        dst.set_band_description(1, "Indice_Favorabilidad_AG_E14D54")

    # 2) Reclasificación en 5 categorías operativas ancladas a theta* (0.3635)
    # 1: Muy Baja [0.0000 - 0.1800]
    # 2: Baja     (0.1800 - 0.3635)
    # 3: Moderada [0.3635 - 0.5500]
    # 4: Alta     (0.5500 - 0.7500]
    # 5: Muy Alta (0.7500 - 1.0000]
    zonas = np.zeros(favorabilidad.shape, dtype=np.uint8)
    validos = mascara_valida & np.isfinite(favorabilidad)

    zonas[validos & (favorabilidad <= 0.1800)] = 1
    zonas[validos & (favorabilidad > 0.1800) & (favorabilidad < theta_opt)] = 2
    zonas[validos & (favorabilidad >= theta_opt) & (favorabilidad <= 0.5500)] = 3
    zonas[validos & (favorabilidad > 0.5500) & (favorabilidad <= 0.7500)] = 4
    zonas[validos & (favorabilidad > 0.7500)] = 5

    # Filtro de mediana 3x3 para eliminar píxeles aislados ("sal y pimienta")
    zonas_suavizadas = median_filter(zonas, size=3, mode="nearest").astype(np.uint8)
    zonas_suavizadas[~validos] = 0
    # Preservar clase válida si el filtro llevó algún borde válido a 0
    borde_cero = validos & (zonas_suavizadas == 0)
    zonas_suavizadas[borde_cero] = zonas[borde_cero]

    ruta_zonas_tif = DIR_MAPAS / "prospectividad_zonificada_E14D54.tif"
    perfil_zonas = perfil.copy()
    perfil_zonas.update(count=1, dtype="uint8", nodata=0, crs=CRS_UTM, compress="lzw")
    with rasterio.open(ruta_zonas_tif, "w", **perfil_zonas) as dst:
        dst.write(zonas_suavizadas, 1)
        dst.set_band_description(1, "Categorias_Prospectividad_1_a_5")

    # 3) Cálculo de superficies por categoría
    catalogo_clases = {
        1: ("Muy Baja", "0.0000 - 0.1800"),
        2: ("Baja", f"0.1801 - {theta_opt - 0.0001:.4f}"),
        3: ("Moderada", f"{theta_opt:.4f} - 0.5500"),
        4: ("Alta", "0.5501 - 0.7500"),
        5: ("Muy Alta", "0.7501 - 1.0000"),
    }

    area_pixel_m2 = abs(transform.a * transform.e)
    total_pixeles_validos = int(np.sum(zonas_suavizadas > 0))
    resumen_superficies = []

    for clase_id, (nombre_cat, rango_txt) in catalogo_clases.items():
        n_pix = int(np.sum(zonas_suavizadas == clase_id))
        area_km2 = (n_pix * area_pixel_m2) / 1_000_000.0
        pct = (n_pix / total_pixeles_validos) * 100.0 if total_pixeles_validos > 0 else 0.0
        resumen_superficies.append(
            {
                "Clase_ID": clase_id,
                "Categoria": nombre_cat,
                "Rango_Indice_F": rango_txt,
                "Pixeles": n_pix,
                "Superficie_km2": round(area_km2, 2),
                "Porcentaje_Area": round(pct, 2),
            }
        )

    df_superficies = pd.DataFrame(resumen_superficies)
    ruta_tabla_sup = DIR_TABLAS / "tabla_zonificacion_superficies_E14D54.csv"
    df_superficies.to_csv(ruta_tabla_sup, index=False, encoding="utf-8-sig")

    # 4) Vectorización a polígonos (.shp)
    registros_geom = []
    for geom_dict, valor in shapes(
        zonas_suavizadas, mask=(zonas_suavizadas > 0), transform=transform
    ):
        clase_id = int(valor)
        if clase_id not in catalogo_clases:
            continue
        geom_shp = shape(geom_dict)
        area_m2 = float(geom_shp.area)
        nombre_cat, rango_txt = catalogo_clases[clase_id]
        registros_geom.append(
            {
                "Clase_ID": clase_id,
                "Categoria": nombre_cat,
                "Rango_F": rango_txt,
                "Area_ha": round(area_m2 / 10_000.0, 4),
                "Area_km2": round(area_m2 / 1_000_000.0, 6),
                "geometry": geom_shp,
            }
        )

    gdf_poligonos = gpd.GeoDataFrame(registros_geom, crs=CRS_UTM)
    ruta_shp = DIR_MAPAS / "prospectividad_E14D54.shp"
    gdf_poligonos.to_file(ruta_shp)

    # 5) Exportación de blancos prioritarios a .kml
    ruta_kml = DIR_MAPAS / "blancos_prioritarios_E14D54.kml"
    exportar_blancos_kml(gdf_poligonos, ruta_kml)

    # 6) Verificación espacial contra estaciones Ground Truth positivas
    if RUTA_GROUND_TRUTH.exists():
        gdf_gt = gpd.read_file(RUTA_GROUND_TRUTH).to_crs(CRS_UTM)
        col_clase = [c for c in gdf_gt.columns if c.startswith("Clase")][0]
        gdf_pos = gdf_gt[gdf_gt[col_clase] == 1].copy()
        cruce = gpd.sjoin(gdf_pos, gdf_poligonos[["Categoria", "geometry"]], how="left", predicate="within")
        conteo_gt = cruce["Categoria"].value_counts().to_dict()
        print("\n--- DISTRIBUCIÓN DE MUESTRAS POSITIVAS REALES POR ZONA ---")
        for cat_nombre in ["Muy Alta", "Alta", "Moderada", "Baja", "Muy Baja"]:
            print(f"  * {cat_nombre:10s}: {conteo_gt.get(cat_nombre, 0)} estaciones")

    print("\n--- TABLA DE SUPERFICIES POR CATEGORÍA DE PROSPECTIVIDAD ---")
    print(df_superficies.to_string(index=False))
    print("\n[OK] Archivos cartográficos generados en: C:\\ATLAS GEOLOGICO\\Tarea 9\\04_modelos_y_mapas\\")
    print(f"  1. Ráster continuo   : {ruta_fav_tif.name}")
    print(f"  2. Ráster zonificado : {ruta_zonas_tif.name}")
    print(f"  3. Polígonos Vector  : {ruta_shp.name} ({len(gdf_poligonos):,} polígonos)")
    print(f"  4. Blancos 3D KML    : {ruta_kml.name}")


if __name__ == "__main__":
    generar_cartografia_favorabilidad()
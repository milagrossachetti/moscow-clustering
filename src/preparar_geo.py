"""Prepara los límites de los distritos de Moscú para el mapa del notebook 01.

Fuente: data/geo/mo.geojson, límites de los municipios de Moscú (146 polígonos) publicados
por GIS-Lab a partir de OpenStreetMap (© colaboradores de OpenStreetMap, licencia ODbL).

Qué hace:
1. Translitera el nombre ruso de cada polígono al alfabeto latino y lo empareja con el
   nombre del distrito en secondary_market.csv (emparejamiento aproximado con difflib).
2. Une los 5 municipios de Zelenogrado en uno solo, porque el dataset los trata como un
   único distrito ("Zelenograd").
3. Simplifica un poco las geometrías (para que el archivo pese menos) y guarda
   data/geo/distritos_moscu.geojson con las columnas `district` (nombre del dataset, vacío
   si el distrito no tiene anuncios) y `okrug`.

Uso, desde la raíz del repo:  python src/preparar_geo.py
"""
import difflib
import json
import re
import sys
from pathlib import Path

import pandas as pd
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent))
import config  # noqa: E402

GEO = config.ROOT / "data" / "geo"
ENTRADA, SALIDA = GEO / "mo.geojson", GEO / "distritos_moscu.geojson"

OKRUG_LATINO = {"ЦАО": "CAO", "САО": "SAO", "СВАО": "SVAO", "ВАО": "VAO", "ЮВАО": "YuVAO", "ЮАО": "YuAO",
                "ЮЗАО": "YuZAO", "ЗАО": "ZAO", "СЗАО": "SZAO", "ЗелАО": "ZelAO",
                "Новомосковский": "NAO", "Троицкий": "TAO"}
CIRILICO = dict(zip("абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
                    ["a", "b", "v", "g", "d", "e", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o", "p", "r",
                     "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"]))


def clave(texto):
    """Forma comparable de un nombre: minúsculas, sin espacios ni guiones y sin variantes de transliteración."""
    texto = "".join(CIRILICO.get(c, c) for c in texto.lower())
    for a, b in [("yo", "e"), ("ye", "e"), ("iy", "y"), ("yy", "y")]:
        texto = texto.replace(a, b)
    return re.sub(r"[^a-z]", "", texto)


def main():
    anuncios = pd.read_csv(config.SECONDARY_CSV, usecols=["district", "okrug"])
    okrug_dataset = anuncios.groupby("district")["okrug"].first()
    claves_dataset = {clave(d): d for d in okrug_dataset.index}

    features = json.loads(ENTRADA.read_text(encoding="utf-8"))["features"]
    filas = []
    for f in features:
        p = f["properties"]
        okrug = OKRUG_LATINO[p["ABBREV_AO"]]
        if okrug == "ZelAO":
            distrito = "Zelenograd"
        else:
            parecido = difflib.get_close_matches(clave(p["NAME"].strip('"')), claves_dataset, n=1, cutoff=0.95)
            distrito = claves_dataset[parecido[0]] if parecido else ""
        filas.append({"district": distrito, "okrug": okrug_dataset.get(distrito, okrug),
                      "nombre_ru": p["NAME"].strip('"'), "geom": shape(f["geometry"])})

    tabla = pd.DataFrame(filas)
    salida = []
    for (distrito, okrug), grupo in tabla.groupby(["district", "okrug"], sort=True):
        partes = [grupo] if distrito else [grupo.iloc[[i]] for i in range(len(grupo))]
        for parte in partes:
            geom = unary_union(list(parte["geom"])).simplify(0.0004, preserve_topology=True)
            salida.append({"type": "Feature", "geometry": mapping(geom),
                           "properties": {"district": distrito, "okrug": okrug,
                                          "nombre_ru": ", ".join(parte["nombre_ru"])}})

    sin_poligono = sorted(set(okrug_dataset.index) - set(tabla["district"]))
    assert not sin_poligono, f"Distritos del dataset sin polígono: {sin_poligono}"
    SALIDA.write_text(json.dumps({"type": "FeatureCollection", "features": salida}, ensure_ascii=False),
                      encoding="utf-8")
    con_datos = sum(1 for s in salida if s["properties"]["district"])
    print(f"{len(salida)} polígonos guardados en {SALIDA.relative_to(config.ROOT)}: "
          f"{con_datos} distritos del dataset y {len(salida) - con_datos} sin anuncios.")


if __name__ == "__main__":
    main()

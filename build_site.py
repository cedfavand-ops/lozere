#!/usr/bin/env python3
"""
Construit la page statique (dossier site/) : Tn et Tx du lendemain sur la Lozère,
à partir du run ICON-CH1 de 12 UTC (repli sur le run de 9 UTC si le 12Z n'est pas sorti
après --wait-minutes). Rien n'est coloré hors du département.

  python build_site.py                       # télécharge le run 12Z du jour et construit site/
  python build_site.py --npz archive_icon_ch1/20261024T12Z_T_2M.npz   # utilise un run déjà archivé

Fenêtres (heure locale Europe/Paris, jour J = jour du run) :
  Tn : J 18h -> J+1 18h        Tx : J+1 6h -> J+2 6h (tronquée à 33 h d'échéance)

Le modèle de correction 150 m se branche dans apply_model() ; en attendant,
la page affiche l'interpolation brute d'ICON sur la grille 150 m.
"""
import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

TZ = ZoneInfo("Europe/Paris")
GRID_M = 150            # maille de travail (Lambert-93)
FILL_UPSAMPLE = 2       # suréchantillonnage cubique de l'image de couleurs : dégradés doux, sans pixels visibles
SMOOTH_SIGMA = 0.8      # lissage léger (en mailles de 150 m) : bords nets mais arrondis
EXTRA_VARS = ["U_10M", "V_10M", "CLCT"]      # vent à 10 m et nébulosité, pour l'indice d'inversion
OPTIONAL_VARS = ["TOT_PREC", "VMAX_10M", "SNOW_GSP", "SNOW_CON"]   # pluie, rafales, neige : utilisées si elles existent
NODATA_INT = -32768     # valeur "vide" dans les .bin (température x10 en int16)
HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# 1. Tn / Tx sur les fenêtres locales
# --------------------------------------------------------------------------
def tn_tx(values_k, lead_hours, ref_utc):
    """values_k : (n_échéances, n_mailles) en kelvins ; ref_utc : datetime UTC du run."""
    day = ref_utc.astimezone(TZ).date()
    t0 = dt.datetime.combine(day, dt.time(18), TZ)
    tn_win = (t0, t0 + dt.timedelta(days=1))                                  # J 18h -> J+1 18h
    tx_win = (t0 + dt.timedelta(hours=12), t0 + dt.timedelta(days=1, hours=12))  # J+1 6h -> J+2 6h

    valid = [ref_utc + dt.timedelta(hours=int(h)) for h in lead_hours]
    in_tn = np.array([tn_win[0] <= v <= tn_win[1] for v in valid])
    in_tx = np.array([tx_win[0] <= v <= tx_win[1] for v in valid])

    if valid[-1] < tn_win[1]:
        raise RuntimeError(f"Run incomplet : la fenêtre Tn n'est pas couverte (dernière échéance {valid[-1]}).")
    if valid[-1] < tx_win[0] + dt.timedelta(hours=12):
        raise RuntimeError("Run trop court pour estimer Tx (il faut au moins jusqu'à 18h locale J+1).")

    tn = values_k[in_tn].min(axis=0) - 273.15
    tx = values_k[in_tx].max(axis=0) - 273.15
    info = {
        "tn_window_utc": [tn_win[0].astimezone(dt.timezone.utc).isoformat(),
                          tn_win[1].astimezone(dt.timezone.utc).isoformat()],
        "tx_window_utc": [tx_win[0].astimezone(dt.timezone.utc).isoformat(),
                          tx_win[1].astimezone(dt.timezone.utc).isoformat()],
        "tx_truncated_at_utc": valid[-1].isoformat() if valid[-1] < tx_win[1] else None,
    }
    return tn.astype("float32"), tx.astype("float32"), info


# --------------------------------------------------------------------------
# 2. Géométrie : département, grille 150 m, masque
# --------------------------------------------------------------------------
def load_geometry(path):
    from shapely.geometry import shape
    from shapely.ops import unary_union
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    if gj["type"] == "FeatureCollection":
        geoms = [shape(f["geometry"]) for f in gj["features"]]
    elif gj["type"] == "Feature":
        geoms = [shape(gj["geometry"])]
    else:
        geoms = [shape(gj)]
    return unary_union(geoms)


def target_grid(geom_l93):
    from rasterio.transform import from_origin
    x0, y0, x1, y1 = geom_l93.bounds
    xmin, ymin = np.floor(x0 / GRID_M) * GRID_M, np.floor(y0 / GRID_M) * GRID_M
    xmax, ymax = np.ceil(x1 / GRID_M) * GRID_M, np.ceil(y1 / GRID_M) * GRID_M
    w, h = int((xmax - xmin) / GRID_M), int((ymax - ymin) / GRID_M)
    transform = from_origin(xmin, ymax, GRID_M, GRID_M)
    xs = xmin + (np.arange(w) + 0.5) * GRID_M
    ys = ymax - (np.arange(h) + 0.5) * GRID_M
    X, Y = np.meshgrid(xs, ys)
    return transform, X, Y


def load_layers(shape):
    """MNT 150 m et motif d'inversion, sur la grille de la carte ; (None, None) si absents ou incompatibles."""
    dem_p, motif_p = HERE / "data" / "dem_150m_l93.tif", HERE / "data" / "motif_150m_l93.tif"
    if not (dem_p.exists() and motif_p.exists()):
        return None, None
    import rasterio
    with rasterio.open(dem_p) as d:
        dem = d.read(1).astype("float32")
    with rasterio.open(motif_p) as m:
        motif = m.read(2).astype("float32")
    if dem.shape != shape or motif.shape != shape:
        print(f"Couches MNT/motif de taille {dem.shape}/{motif.shape} != grille {shape} : relancer 'Préparer les données'.")
        return None, None
    return dem, np.nan_to_num(motif, nan=0.0)


def apply_model(tn, tx, X, Y, ctx):
    """
    Correction 150 m (voir model.py). tn, tx : champs ICON interpolés sur la grille 150 m, en °C.
    ctx : pts (mailles ICON en Lambert-93), lat, lon, lead_hours, run_utc, extra (U_10M, V_10M, CLCT),
          hsurf (altitude du relief ICON), inside (masque du département).
    Renvoie (tn, tx, info) ; sans MNT/motif, renvoie ICON brut.
    """
    import model
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter

    info = {"model": "icon_brut"}
    dem, motif = load_layers(X.shape)
    if dem is None:
        print("MNT ou motif absent : carte = ICON brut interpolé (sans correction).")
        return tn, tx, info

    pts, inside = ctx["pts"], ctx["inside"]

    # Altitude du relief vu par ICON : champ 'h' du fichier de grille s'il est cohérent avec le MNT,
    # sinon MNT lissé à l'échelle d'une maille ICON.
    z_icon, z_src = None, "mnt_lisse"
    hs = ctx.get("hsurf")
    if hs is not None and len(hs) == len(pts):
        zg = griddata(pts, hs, (X, Y), method="linear")
        ok, r, mad = model.hsurf_ok(zg, dem)
        print(f"Relief ICON (champ h) vs MNT : corrélation {r:.2f}, écart moyen {mad:.0f} m -> "
              f"{'utilisé' if ok else 'REJETÉ (incohérent)'}")
        if ok:
            z_icon, z_src = zg, "icon_h"
    if z_icon is None:
        z_icon = gaussian_filter(dem, 500.0 / GRID_M, mode="nearest")
        print("Relief ICON : MNT lissé sur ~1 km (champ h indisponible ou rejeté).")
    z_icon = np.where(np.isfinite(z_icon), z_icon, gaussian_filter(dem, 500.0 / GRID_M, mode="nearest"))

    # Indice d'inversion alpha à partir des prévisions ICON de la nuit
    extra = ctx.get("extra", {})
    u, v, c = extra.get("U_10M"), extra.get("V_10M"), extra.get("CLCT")
    wind = np.hypot(u, v) if (u is not None and v is not None) else None
    for name, arr in (("vent (U_10M, V_10M)", wind), ("nébulosité (CLCT)", c)):
        if arr is None:
            print(f"ATTENTION : {name} indisponible -> facteur neutre (0,5).")
    night = model.night_leads(ctx["lead_hours"], ctx["run_utc"], float(np.mean(ctx["lat"])), float(np.mean(ctx["lon"])))
    idx = np.flatnonzero(night)
    if len(idx) < 4:
        raise ValueError(f"Seulement {len(idx)} heures de nuit : run trop court ?")
    from scipy.interpolate import LinearNDInterpolator
    xy = np.column_stack([X.ravel(), Y.ravel()])

    def hourly_grid(arr):
        """(n_échéances, n_mailles) -> (n_heures de nuit, ny, nx) par interpolation linéaire des mailles d'ICON."""
        vals = arr[idx].T
        g = LinearNDInterpolator(pts, vals)(xy)
        miss = ~np.isfinite(g)
        if miss.any():
            g[miss] = np.broadcast_to(np.nanmean(vals, axis=0), g.shape)[miss]
        return g.T.reshape((len(idx),) + X.shape)

    w_h = hourly_grid(wind) if wind is not None else None
    if c is not None:
        c_arr = c / 100.0 if np.nanmax(c) > 1.5 else c
        c_h = hourly_grid(c_arr)
    else:
        c_h = None
    shelter = np.clip(-motif / model.SHELTER_MOTIF, 0.0, 1.0)         # 1 dans une cuvette froide, 0 sur terrain exposé
    nh = len(idx)
    alpha = model.alpha_dynamic(None if w_h is None else w_h.reshape(nh, -1),
                                None if c_h is None else c_h.reshape(nh, -1), shelter.ravel()).reshape(X.shape)
    w_g = None if w_h is None else w_h.mean(axis=0)               # moyennes de la nuit, pixel par pixel
    c_g = None if c_h is None else c_h.mean(axis=0)
    w_m = None if w_g is None else float(w_g.mean())
    c_m = None if c_g is None else float(c_g.mean())

    def pct(a):
        return [float(np.nanpercentile(a[ctx["inside"]], q)) for q in (10, 50, 90)]

    if w_g is not None:
        p10, p50, p90 = pct(w_g)
        print(f"Vent nocturne à 10 m dans le département : moyenne {w_g[ctx['inside']].mean():.1f} m/s "
              f"(10e-90e centiles : {p10:.1f} à {p90:.1f})")
    if c_g is not None:
        p10, p50, p90 = pct(c_g)
        print(f"Nébulosité nocturne dans le département : moyenne {100 * c_g[ctx['inside']].mean():.0f} % "
              f"(10e-90e centiles : {100 * p10:.0f} à {100 * p90:.0f} %)")
    p10, p50, p90 = pct(alpha)
    print(f"Indice radiatif heure par heure et pixel par pixel ({nh} heures de nuit) : moyenne {alpha[ctx['inside']].mean():.2f} "
          f"(10e-90e centiles : {p10:.2f} à {p90:.2f})")
    for name_, arr_ in (("vent (U_10M, V_10M)", w_h), ("nébulosité (CLCT)", c_h)):
        if arr_ is None:
            print(f"ATTENTION : {name_} indisponible -> facteur neutre (0,5).")
    forced = ctx.get("force_alpha")
    if forced is not None:
        alpha = np.full_like(alpha, float(forced))
        print(f"DÉMONSTRATION : indice d'inversion forcé à {float(forced):.2f} (ce n'est PAS la prévision réelle).")

    state = model.load_state(HERE / "history" / model.STATE_NAME)
    print(f"Correction radiative : gain sur le motif froid x{state['gain_neg']:.2f}, biais {state['bias']:+.2f} °C "
          f"({state['n_updates']} ajustements sur les stations)")
    # Ancrage sur les stations : chaque station a appris sa propre amplitude (update_state.py)
    S = None
    anchored = []
    if state.get("stations") and ctx.get("to_l93") is not None and ctx.get("transform") is not None:
        for st in load_stations():
            if st["id"] in state["stations"]:
                x, y = ctx["to_l93"].transform(float(st["lon"]), float(st["lat"]))
                anchored.append({"id": st["id"], "x": x, "y": y,
                                 "motif": float(sample_grid(motif, ctx["transform"], [x], [y])[0]),
                                 "dem": float(sample_grid(dem, ctx["transform"], [x], [y])[0])})
        S = model.station_field(X, Y, motif, dem, anchored, state)
        print(f"Ancrage aux stations : {len(anchored)} stations, terme de -{abs(S.min()):.1f} à {S.max():+.1f} °C par unité d'indice")
    tn2, tx2 = model.apply_correction(tn, tx, dem, z_icon, alpha, motif, state, S)
    ctx["layers"] = {"alpha": alpha, "motif": motif, "dz": np.clip(dem - z_icon, -model.MAX_DZ, model.MAX_DZ),
                     "term": model.radiative_term(alpha, motif, state),
                     "station_term": np.clip(alpha, 0, 1) * (S if S is not None else 0.0) * np.ones(X.shape)}
    d_tn, d_tx = (tn2 - tn)[inside], (tx2 - tx)[inside]
    print(f"Nuit retenue : {int(night.sum())} échéances ; alpha moyen {alpha[inside].mean():.2f} "
          f"(min {alpha[inside].min():.2f}, max {alpha[inside].max():.2f})")
    print(f"Correction Tn : médiane {np.median(d_tn):+.2f} °C, de {d_tn.min():+.1f} à {d_tn.max():+.1f} ; "
          f"correction Tx : médiane {np.median(d_tx):+.2f} °C, de {d_tx.min():+.1f} à {d_tx.max():+.1f}")
    if max(np.abs(d_tn).max(), np.abs(d_tx).max()) > 8:
        print("ATTENTION : correction supérieure à 8 °C en certains points, à vérifier.")

    info = {
        "model": "icon+motif",
        "alpha_mean": float(alpha[inside].mean()),
        "alpha_min": float(alpha[inside].min()),
        "alpha_max": float(alpha[inside].max()),
        "night_hours": int(night.sum()),
        "alpha_p10": pct(alpha)[0], "alpha_p90": pct(alpha)[2],
        "wind_night_mean": None if w_g is None else float(w_g[inside].mean()),
        "wind_night_p10": None if w_g is None else pct(w_g)[0], "wind_night_p90": None if w_g is None else pct(w_g)[2],
        "cloud_night_mean": None if c_g is None else float(c_g[inside].mean()),
        "cloud_night_p10": None if c_g is None else pct(c_g)[0], "cloud_night_p90": None if c_g is None else pct(c_g)[2],
        "z_icon_source": z_src,
        "stations_anchored": len(anchored),
        "gain_neg": state["gain_neg"],
        "bias": state["bias"],
        "alpha_forced": None if forced is None else float(forced),
        "missing_inputs": [n for n, a_ in (("vent", wind), ("nebulosite", c)) if a_ is None],
    }
    return tn2, tx2, info


def to_mercator(arr, transform):
    """Reprojette la grille L93 vers Web Mercator (nécessaire pour L.imageOverlay)."""
    import rasterio
    from rasterio.transform import array_bounds, from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds
    h, w = arr.shape
    west, south, east, north = array_bounds(h, w, transform)
    mx0, my0, mx1, my1 = transform_bounds("EPSG:2154", "EPSG:3857", west, south, east, north)
    res = GRID_M / np.cos(np.radians(44.5))      # ~ 150 m au sol à cette latitude
    dw, dh = int(np.ceil((mx1 - mx0) / res)), int(np.ceil((my1 - my0) / res))
    dst_tr = from_origin(mx0, my1, res, res)
    dst = np.full((dh, dw), np.nan, dtype="float32")
    reproject(arr, dst, src_transform=transform, src_crs="EPSG:2154",
              dst_transform=dst_tr, dst_crs="EPSG:3857",
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
    bounds = (mx0, my1 - dh * res, mx0 + dw * res, my1)    # xmin, ymin, xmax, ymax effectifs
    return dst, bounds


# --------------------------------------------------------------------------
# 3. Rendu : PNG transparent + binaire pour la lecture au clic
# --------------------------------------------------------------------------
def color_scale(arr):
    vmin = float(np.floor(np.nanpercentile(arr, 0.5)))
    vmax = float(np.ceil(np.nanpercentile(arr, 99.5)))
    return (vmin, vmax) if vmax > vmin else (vmin, vmin + 1.0)


def get_cmap(name):
    """
    « lozere » : du plus froid au plus chaud, rose -> mauve -> bleu foncé -> bleu -> cyan -> vert -> jaune
    -> orange -> rouge -> rouge sombre (la fin est la palette « turbo »). Tout autre nom : palette matplotlib.
    """
    from matplotlib import colormaps
    if name != "lozere":
        return colormaps[name]
    from matplotlib.colors import LinearSegmentedColormap, to_hex
    turbo = colormaps["turbo"]
    cold = [(0.00, "#ffc2e9"),    # rose clair : température la plus froide
            (0.05, "#ff6fcf"),    # rose vif
            (0.10, "#c34fe0"),    # mauve
            (0.15, "#7a37d4")]    # violet
    n = 16
    warm = [(0.20 + 0.80 * i / n, to_hex(turbo(0.06 + 0.94 * i / n))) for i in range(n + 1)]   # turbo : bleu foncé -> rouge sombre
    return LinearSegmentedColormap.from_list("lozere", cold + warm, N=512)


# ---------------------------------------------------------------------------------------------------------------
# Palettes : bloc FROID (4 couleurs : rose pâle, violet, bleu foncé, bleu) calé sur le MINIMUM de la carte, puis bloc CHAUD
# en températures ABSOLUES (couleur, °C), pour qu'aucune couleur chaude ne s'affiche sur des valeurs froides.
OFF_VIOLET, OFF_VIOLET_END, OFF_DARKBLUE, OFF_BLUE = 0.30, 0.85, 1.00, 1.50   # décalages (°C) au-dessus du minimum
T_COLD_LIMIT = 6.0     # °C : au-delà, le bloc froid n'est plus calé sur le minimum (il resterait trop chaud pour être « froid »)

_U = ["#FA8FF8", "#9C0799", "#250570", "#0B8BF4", "#27F5EB", "#27F591", "#27F53C", "#73F527", "#BBF527", "#FAF602",
      "#FAE902", "#FAC002", "#FA8A02", "#FA5D02", "#C80909", "#FA0259", "#FA029B", "#FA02E9"]
PALETTES = {
    # palette par défaut, DYNAMIQUE : toutes les teintes sont réparties sur l'étendue réelle de la carte (contraste maximal).
    # Froid calé sur le minimum (rose pâle, violet, bleu foncé, bleu) ; ensuite cyan, vert, vert-jaune, jaune vif (aux 7/10
    # de l'étendue), orange, orange vif et rouge vif au maximum. Des planchers en °C évitent le jaune, l'orange et le rouge
    # sur les valeurs négatives ou proches de 0 °C quand toute la carte est très froide.
    "lozere": {
        "cold": ["#ffc2e9", "#8e3fd6", "#22249a", "#2f7bff"],
        "warm_frac": [("#19d3f0", 0.18), ("#3ee06a", 0.38), ("#b6ec2f", 0.55), ("#ffe600", 0.70),
                      ("#ff9d00", 0.84), ("#ff5a00", 0.93), ("#ff1a1a", 1.00)],
        "floors": {"#ffe600": 2.0, "#ff9d00": 4.0, "#ff5a00": 5.5, "#ff1a1a": 7.0},
    },
    # ancienne palette de jour en températures absolues (jaune à +13 °C, rouge à +26 °C)
    "lozere_abs": {
        "cold": ["#ffc2e9", "#8e3fd6", "#22249a", "#2f7bff"],
        "warm": [("#19d3f0", 3.0), ("#3ee06a", 7.0), ("#b6ec2f", 10.0), ("#ffe600", 13.0),
                 ("#ff9d00", 18.0), ("#ff5a00", 22.0), ("#ff1a1a", 26.0)],
    },
    # Tn : palette en TEMPÉRATURES ABSOLUES, pensée pour les nuits : le froid est détaillé (une teinte nouvelle tous les 2 °C),
    # les cuvettes à froid (-6 °C et moins) sont bleu foncé à violet, et le jaune / l'orange sont réservés aux valeurs douces.
    "tn": {
        "stops": [(-10.0, "#ffc2e9"),    # rose pâle
                  (-8.0, "#8e3fd6"),     # violet
                  (-6.0, "#22249a"),     # bleu foncé
                  (-4.0, "#2f7bff"),     # bleu
                  (-2.0, "#00e5ff"),     # cyan
                  (0.0, "#00e0a0"),      # turquoise
                  (2.0, "#3ee06a"),      # vert
                  (4.0, "#b6ec2f"),      # vert-jaune
                  (6.0, "#ffe600"),      # jaune vif
                  (9.0, "#ff9d00"),      # orange
                  (12.0, "#ff5a00"),     # orange vif
                  (15.0, "#ff1a1a")],    # rouge vif
    },
    # palette à 18 couleurs proposée par l'utilisateur (cyan à +3 °C ... fuchsia à +36 °C)
    "turbo18": {
        "cold": _U[:4],
        "warm": list(zip(_U[4:], [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 14.5, 16.5, 19.0, 22.0, 26.0, 30.0, 33.0, 36.0])),
    },
}


# Palettes à ÉCHELLE FIXE (valeur, couleur) pour la pluie, la neige et les rafales
FIXED_PALETTES = {
    "rain": [(0.0, "#f4f8ff"), (0.2, "#cfe6ff"), (1.0, "#8cc4ff"), (3.0, "#3f93f5"), (7.0, "#1c5fd6"), (15.0, "#2d2db0"),
             (30.0, "#7a2bbf"), (60.0, "#c21fb4"), (100.0, "#ff1f8a")],
    "snow": [(0.0, "#f4f8ff"), (0.5, "#dff3ff"), (2.0, "#a8dcff"), (5.0, "#6fb8ff"), (10.0, "#4a86f0"), (20.0, "#5b4fd6"),
             (40.0, "#9a3fd0"), (70.0, "#d93fb8")],
    "gust": [(0.0, "#e8f5e9"), (20.0, "#d9f2d9"), (40.0, "#7fd67f"), (55.0, "#d5e84a"), (70.0, "#ffd23a"), (90.0, "#ff9a1f"),
             (110.0, "#ff4d1f"), (130.0, "#d6124a"), (160.0, "#8b1a9c")],
}
PRODUCTS = {
    "rain": {"label": "Pluie 24 h", "unit": "mm", "decimals": 1},
    "snow": {"label": "Neige 24 h", "unit": "cm", "decimals": 1},
    "gust": {"label": "Rafales max", "unit": "km/h", "decimals": 0},
}


def fixed_rgb(values, name):
    from matplotlib.colors import to_rgb
    T = np.array([a for a, _ in FIXED_PALETTES[name]])
    C = np.array([to_rgb(c) for _, c in FIXED_PALETTES[name]])
    v = np.asarray(values, dtype=float)
    return np.stack([np.interp(v, T, C[:, j]) for j in range(3)], axis=-1)


def fixed_stops(vmin, vmax, name):
    from matplotlib.colors import to_hex
    span = float(vmax - vmin)
    stops = [[0.0, to_hex(fixed_rgb(vmin, name))]]
    for a, c in FIXED_PALETTES[name]:
        pos = (a - vmin) / span
        if 1e-6 < pos < 1 - 1e-6:
            stops.append([round(pos, 5), c])
    stops.append([1.0, to_hex(fixed_rgb(vmax, name))])
    return stops


def lozere_anchors(vmin, vmax, pal="lozere"):
    """
    Ancres (température, couleur) d'une palette de PALETTES, températures croissantes :
      - FROID calé sur le minimum de la carte : le point le plus froid est de la 1re couleur (rose pâle) ; dès +0,3 °C
        au-dessus : 2e couleur (violet) ; dès +1,0 °C : 3e (bleu foncé) ; dès +1,5 °C : 4e (bleu) ;
      - CHAUD en températures absolues, sans jamais de jaune ni d'orange sur des valeurs négatives ou proches de 0 °C.
    Si le minimum de la carte dépasse +1 °C (carte sans gel), le bloc froid reste calé sur +1 °C : la carte démarre alors
    directement dans les bleus/cyan selon sa température réelle. Plage étroite (< 6 °C) : décalages du froid réduits.
    """
    if "stops" in PALETTES[pal]:                          # palette entièrement en températures absolues
        st = PALETTES[pal]["stops"]
        return [(-100.0, st[0][1])] + [(float(t), c) for t, c in st] + [(100.0, st[-1][1])]
    cold, warm = PALETTES[pal]["cold"], PALETTES[pal].get("warm", [])
    base = min(float(vmin), T_COLD_LIMIT)
    R = max(float(vmax) - base, 0.5)
    k = min(1.0, R / 6.0)
    pts = [(base, cold[0]), (base + OFF_VIOLET * k, cold[0]), (base + (OFF_VIOLET + 0.15) * k, cold[1]),
           (base + OFF_VIOLET_END * k, cold[1]), (base + OFF_DARKBLUE * k, cold[2]), (base + OFF_BLUE * k, cold[3])]
    last = pts[-1][0]
    spec = PALETTES[pal]
    if "warm_frac" in spec:                               # mode dynamique : réparti sur l'étendue de la carte
        t_b = last
        span = max(float(vmax) - t_b, 0.8)
        floors = spec.get("floors", {})
        for color, frac in spec["warm_frac"]:
            t = max(t_b + span * frac, floors.get(color, -1e9), last + 0.4)
            pts.append((t, color))
            last = t
        return [(-100.0, cold[0])] + pts + [(last + 100.0, spec["warm_frac"][-1][0])]
    for color, t_abs in warm:
        t = max(t_abs, last + 0.5)
        pts.append((t, color))
        last = t
    return [(-100.0, cold[0])] + pts + [(last + 100.0, warm[-1][0])]


def lozere_rgb(values, vmin, vmax, pal="lozere"):
    from matplotlib.colors import to_rgb
    pts = lozere_anchors(vmin, vmax, pal)
    T = np.array([p[0] for p in pts])
    cols = np.array([to_rgb(p[1]) for p in pts])
    v = np.asarray(values, dtype=float)
    return np.stack([np.interp(v, T, cols[:, j]) for j in range(3)], axis=-1)


def palette_stops(vmin, vmax, cmap_name="lozere"):
    """Couleurs de la légende : liste [position entre 0 et 1, couleur], positions croissantes."""
    from matplotlib.colors import to_hex
    if cmap_name in FIXED_PALETTES:
        return fixed_stops(vmin, vmax, cmap_name)
    if cmap_name not in PALETTES:
        pal = palette_hex(cmap_name)
        return [[i / (len(pal) - 1), c] for i, c in enumerate(pal)]
    pts = lozere_anchors(vmin, vmax, cmap_name)
    span = float(vmax - vmin)
    stops = [[0.0, to_hex(lozere_rgb(vmin, vmin, vmax, cmap_name))]]
    for t, c in pts:
        pos = (t - vmin) / span
        if 1e-6 < pos < 1 - 1e-6:
            stops.append([round(pos, 5), c])
    stops.append([1.0, to_hex(lozere_rgb(vmax, vmin, vmax, cmap_name))])
    return stops


def colorize(arr, vmin, vmax, cmap_name="lozere"):
    from PIL import Image
    if cmap_name in FIXED_PALETTES:
        rgb = fixed_rgb(np.nan_to_num(arr, nan=vmin), cmap_name)
        rgba = np.concatenate([(rgb * 255).round().astype("uint8"), np.zeros(rgb.shape[:-1] + (1,), "uint8")], axis=-1)
        rgba[..., 3] = np.where(np.isnan(arr), 0, 255)
        return Image.fromarray(rgba, "RGBA")
    if cmap_name in PALETTES:
        rgb = lozere_rgb(np.nan_to_num(arr, nan=vmin), vmin, vmax, cmap_name)
        rgba = np.concatenate([(rgb * 255).round().astype("uint8"), np.zeros(rgb.shape[:-1] + (1,), "uint8")], axis=-1)
        rgba[..., 3] = np.where(np.isnan(arr), 0, 255)
        return Image.fromarray(rgba, "RGBA")
    norm = np.clip((np.nan_to_num(arr, nan=vmin) - vmin) / (vmax - vmin), 0, 1)
    rgba = (get_cmap(cmap_name)(norm) * 255).astype("uint8")
    rgba[..., 3] = np.where(np.isnan(arr), 0, 255)       # transparent hors Lozère
    return Image.fromarray(rgba, "RGBA")


def palette_hex(cmap_name, n=17):
    """Échantillon de couleurs (repli de la légende) : palette nommée de PALETTES, sinon palette matplotlib."""
    from matplotlib import colors
    if cmap_name in PALETTES:
        return [colors.to_hex(lozere_rgb(t, -5.0, 15.0, cmap_name)) for t in np.linspace(-5.0, 15.0, n)]
    cm = get_cmap(cmap_name)
    return [colors.to_hex(cm(i / (n - 1))) for i in range(n)]


def veil_image(alpha):
    """Voile gris-bleu d'autant plus opaque que l'indice radiatif est faible (ciel couvert, vent) ; transparent si l'indice vaut 1."""
    from PIL import Image
    nan = np.isnan(alpha)
    a = np.clip(np.nan_to_num(alpha, nan=1.0), 0.0, 1.0)
    rgba = np.zeros(a.shape + (4,), dtype="uint8")
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = 70, 75, 95
    rgba[..., 3] = np.where(nan, 0, np.round(255 * 0.75 * (1.0 - a))).astype("uint8")
    return Image.fromarray(rgba, "RGBA")


def encode_int16(arr):
    q = np.clip(np.rint(np.nan_to_num(arr, nan=0) * 10), -3200, 3200).astype("<i2")
    q[np.isnan(arr)] = NODATA_INT
    return q.tobytes()


# --------------------------------------------------------------------------
# 4. Construction du site
# --------------------------------------------------------------------------
def upsample_fill(a, factor=FILL_UPSAMPLE):
    """Champ complet -> image plus fine par spline cubique (les éventuelles mailles vides sont comblées d'abord)."""
    from scipy.ndimage import distance_transform_edt, zoom
    bad = ~np.isfinite(a)
    if bad.any():
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        a = a[tuple(idx)]
    return zoom(a, factor, order=3, mode="nearest").astype("float32")


def weather_fields(extra, t2m_k, lead_hours, run_utc):
    """
    Pluie, neige et rafales de la journée locale du lendemain (0 h - 0 h), PAR MAILLE d'ICON.
    Renvoie ({nom: valeurs}, {nom: note}) ; les produits dont les variables ICON manquent sont simplement absents.
    """
    import products
    leads = np.asarray(lead_hours)
    win = products.day_window(run_utc, leads)
    period = f"Du {win['start_local']:%d/%m} 0 h au {win['end_local']:%d/%m} 0 h (heure locale)"
    fields, notes = {}, {}
    P = extra.get("TOT_PREC")
    if P is not None:
        r, ex = products.rain24(P, leads, win)
        fields["rain"] = r
        notes["rain"] = f"{period}. Cumul ICON-CH1 interpolé, sans correction de relief." + (
            f" Les {ex} dernière(s) heure(s) manquante(s) sont complétées au rythme des 6 heures précédentes." if ex else "")
        parts = [extra[k] for k in ("SNOW_GSP", "SNOW_CON") if k in extra]
        if parts:
            sn, ex2 = products.snow24_from_accumulated(parts, leads, win)
            how = "Neige simulée par ICON (équivalent en eau, converti à 1 cm de neige fraîche par mm d'eau)."
        elif t2m_k is not None:
            sn, ex2 = products.snow24_derived(P, t2m_k - 273.15, leads, win)
            how = ("Neige ESTIMÉE : précipitations des heures où la température d'ICON est proche de 0 °C ou négative, "
                   "converties à 1 cm de neige fraîche par mm d'eau.")
        else:
            sn, ex2, how = None, 0, ""
        if sn is not None:
            fields["snow"] = sn
            notes["snow"] = f"{period}. {how}" + (f" Les {ex2} dernière(s) heure(s) manquante(s) sont complétées." if ex2 else "")
    u, v = extra.get("U_10M"), extra.get("V_10M")
    if u is not None and v is not None:
        vm = extra.get("VMAX_10M")
        g, bearing, uu, vv = products.gust24(vm, u, v, leads, win)
        fields["gust"], fields["gust_u"], fields["gust_v"] = g * 3.6, uu, vv
        notes["gust"] = (f"{period}. " + ("Rafale maximale d'ICON-CH1 (VMAX_10M)." if vm is not None else
                         "Rafale ESTIMÉE (1,6 x vent moyen) : VMAX_10M indisponible.")
                         + " Flèche : sens vers lequel souffle le vent au moment de la rafale maximale.")
    return fields, notes


def smooth_field(a, sigma=SMOOTH_SIGMA):
    """Lissage gaussien léger ; comble d'abord les éventuelles mailles sans valeur par le plus proche voisin."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    bad = ~np.isfinite(a)
    if bad.any():
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        a = a[tuple(idx)]
    return gaussian_filter(a, sigma, mode="nearest").astype("float32")


def load_stations():
    """Stations à suivre : data/stations_infoclimat.json, stations_meteofrance.json et stations_datacake.json."""
    stations = []
    for fname, source in (("stations_infoclimat.json", "infoclimat"), ("stations_meteofrance.json", "meteofrance"),
                          ("stations_datacake.json", "datacake")):
        p = HERE / "data" / fname
        if p.exists():
            for st in json.loads(p.read_text(encoding="utf-8")):
                st = dict(st)
                st["source"] = source
                stations.append(st)
    return stations


def sample_grid(arr, transform, xs, ys):
    """Valeur d'une grille 150 m (Lambert-93) aux points (xs, ys), par interpolation bilinéaire."""
    from scipy.ndimage import map_coordinates
    cols = (np.asarray(xs, dtype=float) - transform.c) / GRID_M - 0.5
    rows = (transform.f - np.asarray(ys, dtype=float)) / GRID_M - 0.5
    return map_coordinates(arr, [rows, cols], order=1, mode="nearest")


def record_history(tn, tx, tn_pre, tx_pre, layers, transform, to_l93, run_utc, win_info, model_info):
    """
    Enregistre dans history/forecast_AAAA-MM-JJ.json les valeurs prévues (corrigées et ICON seul) aux stations,
    avec les fenêtres de prévision : verify.py les comparera le lendemain aux observations.
    """
    stations = load_stations()
    if not stations:
        print("Aucune station configurée (data/stations_*.json) : historique non enregistré.")
        return
    lon = [float(st["lon"]) for st in stations]
    lat = [float(st["lat"]) for st in stations]
    xs, ys = to_l93.transform(lon, lat)
    cols = {"tn": sample_grid(tn, transform, xs, ys), "tx": sample_grid(tx, transform, xs, ys),
            "tn_icon": sample_grid(tn_pre, transform, xs, ys), "tx_icon": sample_grid(tx_pre, transform, xs, ys)}
    if layers:
        for k in ("alpha", "motif", "dz", "term", "station_term"):
            if k in layers:
                cols[k] = sample_grid(layers[k], transform, xs, ys)
        cols["motif_term"] = cols.pop("term") if "term" in cols else None
        if cols["motif_term"] is None:
            del cols["motif_term"]
    rows = []
    for i, st in enumerate(stations):
        row = {"id": st["id"], "name": st.get("name"), "source": st["source"],
               "lat": st["lat"], "lon": st["lon"], "z_station": st.get("elevation")}
        row.update({k: round(float(v[i]), 2) for k, v in cols.items()})
        rows.append(row)
    day = run_utc.astimezone(TZ).date().isoformat()
    rec = {"day": day, "run_utc": run_utc.isoformat(),
           "tn_window_utc": win_info["tn_window_utc"], "tx_window_utc": win_info["tx_window_utc"],
           "tx_truncated_at_utc": win_info.get("tx_truncated_at_utc"), "fallback": win_info.get("fallback"),
           "model": model_info.get("model"), "alpha_mean": model_info.get("alpha_mean"),
           "wind_night_mean": model_info.get("wind_night_mean"), "cloud_night_mean": model_info.get("cloud_night_mean"),
           "gain_neg": model_info.get("gain_neg"), "bias": model_info.get("bias"),
           "stations": rows}
    path = HERE / "history" / f"forecast_{day}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Historique : prévision aux {len(rows)} stations enregistrée dans {path.name}")


def render_weather_products(fields, notes, pts, X, Y, inside, transform, out, meta, to_wgs):
    """Écrit pluie.png/.bin, neige, rafales et gust_arrows.json ; complète meta."""
    from scipy.interpolate import griddata
    for pname in ("rain", "snow", "gust"):
        if pname not in fields:
            print(f"  {PRODUCTS[pname]['label']} : variables ICON indisponibles, onglet absent.")
            continue
        spec = PRODUCTS[pname]
        g = griddata(pts, fields[pname], (X, Y), method="linear").astype("float32")
        g = np.where(np.isfinite(g), g, np.nanmean(fields[pname]))
        g = np.maximum(smooth_field(g), 0.0)
        gm = np.where(inside, g, np.nan)
        merc, _ = to_mercator(gm, transform)
        merc_full, _ = to_mercator(g, transform)
        dmax = float(np.nanmax(merc))
        anchors = [a for a, _ in FIXED_PALETTES[pname]]
        vmin_p, vmax_p = 0.0, next((a for a in anchors if a >= dmax and a > 0), anchors[-1])
        colorize(np.maximum(upsample_fill(merc_full), 0.0), vmin_p, vmax_p, pname).convert("RGB").save(out / f"{pname}.png", optimize=True)
        (out / f"{pname}.bin").write_bytes(encode_int16(merc_full))
        meta[pname] = {"vmin": vmin_p, "vmax": float(vmax_p), "min": float(np.nanmin(merc)), "max": dmax,
                       "stops": palette_stops(vmin_p, vmax_p, pname), "cmap": pname, "label": spec["label"],
                       "unit": spec["unit"], "decimals": spec["decimals"], "lines": False, "note": notes[pname]}
        print(f"  {spec['label']} : de {meta[pname]['min']:.1f} à {dmax:.1f} {spec['unit']} dans le département")
        if pname == "gust":
            uu = griddata(pts, fields["gust_u"], (X, Y), method="linear")
            vv = griddata(pts, fields["gust_v"], (X, Y), method="linear")
            uu, vv = (np.where(np.isfinite(a), a, 0.0) for a in (uu, vv))
            step_c = max(int(round(3000.0 / GRID_M)), 1)                       # une flèche tous les 3 km
            arrows = []
            for r_ in range(step_c // 2, X.shape[0], step_c):
                for c_ in range(step_c // 2, X.shape[1], step_c):
                    if not inside[r_, c_]:
                        continue
                    lon_, lat_ = to_wgs.transform(float(X[r_, c_]), float(Y[r_, c_]))
                    bearing = (np.degrees(np.arctan2(uu[r_, c_], vv[r_, c_])) + 360.0) % 360.0
                    arrows.append({"lat": round(lat_, 5), "lon": round(lon_, 5), "dir": round(float(bearing)),
                                   "g": round(float(g[r_, c_])), "i": c_ // step_c, "j": r_ // step_c})
            (out / "gust_arrows.json").write_text(json.dumps(arrows, separators=(",", ":")), encoding="utf-8")
            meta["gust"]["arrows"] = len(arrows)


def build_site(lat, lon, tn_pts, tx_pts, run_utc, win_info, geojson, out_dir, cmap="lozere", ctx=None):
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_bounds
    from scipy.interpolate import griddata
    from shapely.ops import transform as shp_transform

    to_l93 = Transformer.from_crs(4326, 2154, always_xy=True)
    geom = load_geometry(geojson)
    geom_l93 = shp_transform(to_l93.transform, geom)
    transform, X, Y = target_grid(geom_l93)
    h, w = X.shape

    px, py = to_l93.transform(lon, lat)
    pts = np.column_stack([px, py])
    tn = griddata(pts, tn_pts, (X, Y), method="linear").astype("float32")
    tx = griddata(pts, tx_pts, (X, Y), method="linear").astype("float32")
    tn_pre, tx_pre = tn.copy(), tx.copy()                # ICON seul, avant correction (pour l'historique)

    inside = geometry_mask([geom_l93], out_shape=(h, w), transform=transform, invert=True)
    ctx = dict(ctx or {}, run_utc=run_utc, pts=pts, lat=lat, lon=lon, inside=inside, to_l93=to_l93, transform=transform)
    tn, tx, model_info = apply_model(tn, tx, X, Y, ctx)
    tn, tx = smooth_field(tn), smooth_field(tx)          # lissage léger : bords nets mais arrondis
    tn_full, tx_full = tn.copy(), tx.copy()              # champs sur toute l'emprise (pour les contours)
    if ctx.get("record", True) and ctx.get("force_alpha") is None:    # jamais pour la page de démonstration
        try:
            record_history(tn_full, tx_full, tn_pre, tx_pre, ctx.get("layers"), transform, to_l93,
                           run_utc, win_info, model_info)
        except Exception as e:
            print(f"Historique non enregistré ({type(e).__name__}: {e})")
    tn[~inside] = np.nan
    tx[~inside] = np.nan

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_utc": run_utc.isoformat(),
        "grid_m": GRID_M,
        "palette": palette_hex(cmap),
        "cmap": cmap,
        **win_info,
        **model_info,
    }
    for name, arr, arr_full in (("tn", tn, tn_full), ("tx", tx, tx_full)):
        merc, bounds = to_mercator(arr, transform)
        pal = "tn" if (cmap == "lozere" and name == "tn") else cmap       # Tn : palette de nuit (absolue) ; Tx : palette dynamique
        if pal in PALETTES:     # palette calée sur le minimum et le maximum réels de la carte (arrondis au dixième)
            vmin, vmax = round(float(np.nanmin(merc)), 1), round(float(np.nanmax(merc)), 1)
            vmax = max(vmax, vmin + 1.0)
        else:
            vmin, vmax = color_scale(merc)
        merc_full, _ = to_mercator(arr_full, transform)
        # Image de couleurs sur toute l'emprise (le voile blanc de la page la découpe au contour exact du département)
        colorize(upsample_fill(merc_full), vmin, vmax, pal).convert("RGB").save(out / f"{name}.png", optimize=True)
        (out / f"{name}.bin").write_bytes(encode_int16(merc_full))   # champ complet : isolignes et lecture au survol
        meta[name] = {"vmin": vmin, "vmax": vmax,
                      "min": float(np.nanmin(merc)), "max": float(np.nanmax(merc)),
                      "stops": palette_stops(vmin, vmax, pal), "cmap": pal,
                      "label": name.upper()[0] + name[1:], "unit": "°C", "decimals": 1, "lines": True}
        meta["width"], meta["height"] = int(merc.shape[1]), int(merc.shape[0])
        meta["bounds_3857"] = [float(b) for b in bounds]
    # --- Pluie 24 h, neige 24 h, rafales maximales : journée locale du lendemain (0 h - 0 h)
    try:
        fields, notes = weather_fields(ctx.get("extra", {}), ctx.get("t2m_k"), ctx["lead_hours"], run_utc)
    except Exception as e:
        print(f"ATTENTION : pluie, neige et rafales non calculées ({type(e).__name__}: {e})")
        fields, notes = {}, {}
    render_weather_products(fields, notes, pts, X, Y, inside, transform, out, meta,
                            Transformer.from_crs(2154, 4326, always_xy=True))

    if ctx.get("layers") and "alpha" in ctx["layers"]:
        a_m, _ = to_mercator(np.where(inside, ctx["layers"]["alpha"], np.nan).astype("float32"), transform)
        veil_image(a_m).save(out / "alpha.png", optimize=True)
        meta["veil"] = True
    w_, s_, e_, n_ = transform_bounds("EPSG:3857", "EPSG:4326", *meta["bounds_3857"])
    meta["bounds_latlng"] = [[s_, w_], [n_, e_]]

    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    shutil.copy(HERE / "web" / "index.html", out / "index.html")
    shutil.copy(geojson, out / "lozere.geojson")
    if (HERE / "data" / "places.json").exists():
        shutil.copy(HERE / "data" / "places.json", out / "places.json")      # étiquettes des communes
    (out / ".nojekyll").write_text("")
    print(f"Site écrit dans {out}/ ({meta['width']}x{meta['height']} px).")


# --------------------------------------------------------------------------
# 5. Récupération du run 12Z
# --------------------------------------------------------------------------
def default_ref_12z():
    now = dt.datetime.now(dt.timezone.utc)
    ref = now.replace(hour=12, minute=0, second=0, microsecond=0)
    return ref if now >= ref else ref - dt.timedelta(days=1)


def fetch_run(refs, wait_minutes):
    """
    refs : runs par ordre de préférence (ex. [12Z, 9Z]).
    On attend le premier jusqu'à wait_minutes ; sinon on prend le premier repli disponible.
    Le run doit être complet (échéance +33 h présente).
    """
    import archive_icon_ch1 as icon
    first, others = refs[0], refs[1:]
    deadline = time.time() + wait_minutes * 60
    chosen = None
    while True:
        if icon.find_item(first, "T_2M", icon.MAX_HORIZON_H):
            chosen = first
            break
        if time.time() > deadline:
            break
        print(f"Run {first:%H} UTC pas encore complet, nouvelle tentative dans 2 min...")
        time.sleep(120)
    if chosen is None:
        for ref in others:
            if icon.find_item(ref, "T_2M", icon.MAX_HORIZON_H):
                chosen = ref
                print(f"REPLI : run {first:%H} UTC indisponible, utilisation du run {ref:%H} UTC.")
                break
    if chosen is None:
        raise RuntimeError("Aucun des runs demandés n'est complet : "
                           + ", ".join(f"{r:%d/%m %H} UTC" for r in refs))
    optional = []
    for var in OPTIONAL_VARS:
        if icon.find_item(chosen, var, 6):
            optional.append(var)
        else:
            print(f"Variable optionnelle {var} absente chez MeteoSwiss pour ce run.")
    icon.archive_run(chosen, ["T_2M"] + EXTRA_VARS + optional)
    return icon.OUT_DIR / f"{chosen:%Y%m%dT%H}Z_T_2M.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geojson", default=str(HERE / "data" / "lozere.geojson"))
    ap.add_argument("--out", default="site")
    ap.add_argument("--npz", help="Run déjà archivé (format de archive_icon_ch1.py)")
    ap.add_argument("--ref", help="Run UTC, ex. 2026-10-24T12 (défaut : dernier 12Z)")
    ap.add_argument("--wait-minutes", type=int, default=30,
                    help="attente maximale du run 12Z avant repli sur le 9Z")
    ap.add_argument("--no-fallback", action="store_true", help="n'utiliser que le run demandé (pas de repli 9Z)")
    ap.add_argument("--cmap", default="lozere")
    ap.add_argument("--no-history", action="store_true", help="ne pas enregistrer la prévision aux stations")
    ap.add_argument("--force-alpha", type=float, default=None,
                    help="DÉMO : impose l'indice d'inversion (0 à 1) au lieu de la règle météo")
    args = ap.parse_args()

    if args.npz:
        npz = Path(args.npz)
    else:
        ref = (dt.datetime.fromisoformat(args.ref).replace(tzinfo=dt.timezone.utc)
               if args.ref else default_ref_12z())
        refs = [ref] if args.no_fallback else [ref, ref - dt.timedelta(hours=3)]   # 12Z puis 9Z
        npz = fetch_run(refs, args.wait_minutes)

    d = np.load(npz)
    run_utc = dt.datetime.fromisoformat(str(d["ref_utc"]).replace("Z", "+00:00"))
    if run_utc.hour not in (9, 12):
        sys.exit(f"Ce pipeline n'utilise que les runs 12Z (ou 9Z en repli) ; reçu : {run_utc:%H} UTC.")
    tn_pts, tx_pts, info = tn_tx(d["values"], d["lead_hours"], run_utc)
    info["fallback"] = run_utc.hour != 12

    extra = {}
    for var in EXTRA_VARS + OPTIONAL_VARS:
        pv = npz.with_name(npz.name.replace("_T_2M", f"_{var}"))
        if pv.exists():
            dv = np.load(pv)
            if dv["values"].shape == d["values"].shape:
                extra[var] = dv["values"]
                continue
        if var in EXTRA_VARS:
            print(f"Variable {var} absente ou incomplète pour ce run.")
        else:
            print(f"Variable optionnelle {var} non disponible.")
    hsurf = None
    try:
        import archive_icon_ch1 as icon
        hsurf = icon.load_hsurf()
    except Exception as e:   # réseau absent en test local, etc.
        print(f"Altitude du relief ICON indisponible ({type(e).__name__}) : repli sur le MNT lissé.")
    ctx = {"lead_hours": d["lead_hours"], "extra": extra, "t2m_k": d["values"], "hsurf": hsurf, "force_alpha": args.force_alpha,
           "record": not args.no_history}
    build_site(d["lat"], d["lon"], tn_pts, tx_pts, run_utc, info,
               args.geojson, args.out, args.cmap, ctx=ctx)
    for name in ("index.html", "meta.json", "tn.png", "tx.png", "tn.bin", "tx.bin", "lozere.geojson"):
        if not (Path(args.out) / name).exists():
            sys.exit(f"Construction incomplète : {name} manquant dans {args.out}/")


if __name__ == "__main__":
    main()
    # Sortie immédiate, une fois le site vérifié : sur GitHub Actions, l'arrêt normal de l'interpréteur
    # provoquait « double free or corruption » (conflit entre les bibliothèques natives d'ecCodes et de
    # GDAL/PROJ chargées dans le même processus). Tout est déjà écrit sur le disque à ce stade.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

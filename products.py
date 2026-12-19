"""
Produits dérivés des prévisions ICON-CH1 sur la JOURNÉE LOCALE DU LENDEMAIN (de 0 h à 0 h, heure de Paris) :
  - pluie 24 h (mm)  : cumul des précipitations totales TOT_PREC (cumulées depuis le début du run) ;
  - neige 24 h (cm)  : cumul de neige en équivalent eau (SNOW_GSP + SNOW_CON si disponibles), converti en hauteur de
                       neige fraîche : 1 mm d'eau donne environ 1 cm de neige (rapport 10:1) ;
                       sinon estimée : précipitations de chaque heure x part de neige déduite de T_2M, converti de la même façon ;
  - rafale maximale 24 h (km/h) : maximum de VMAX_10M sur la journée, avec la direction du vent (U_10M, V_10M)
                       à l'heure de la rafale maximale.

LIMITE : un run de 12 UTC porte 33 heures, soit jusqu'à 22 h ou 23 h locales du lendemain : les 1 à 2 dernières heures de la
journée sont complétées (précipitations : même rythme que les 6 dernières heures ; rafales : non complétées).
Ces champs sont ceux d'ICON interpolés sur la grille de 150 m, sans correction de relief.
"""
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np

TZ = ZoneInfo("Europe/Paris")
UTC = dt.timezone.utc
SNOW_RATIO = 1.0                  # cm de neige fraîche par mm d'eau : 1 mm d'eau = environ 10 mm de neige = 1 cm (rapport 10:1 ; 6:1 à 15:1 selon la température)
SNOW_T_FULL, SNOW_T_ZERO = 0.5, 2.5   # °C : tout en neige jusqu'à +0,5 ; plus de neige à partir de +2,5
GUST_FACTOR_FALLBACK = 1.6        # rafale estimée = 1,6 x vent moyen, si VMAX_10M est absent (à signaler)


def day_window(run_utc, lead_hours):
    """Fenêtre du lendemain de la date locale du run : de 0 h à 0 h (heure locale) ; échéances correspondantes."""
    day = run_utc.astimezone(TZ).date() + dt.timedelta(days=1)
    a = dt.datetime.combine(day, dt.time(0), TZ)
    b = a + dt.timedelta(days=1)
    La = int(round((a.astimezone(UTC) - run_utc).total_seconds() / 3600))
    Lb = int(round((b.astimezone(UTC) - run_utc).total_seconds() / 3600))
    return {"start_local": a, "end_local": b, "La": La, "Lb": Lb, "Lmax": int(lead_hours[-1])}


def _index(leads, L):
    where = np.flatnonzero(np.asarray(leads) == L)
    if not len(where):
        raise ValueError(f"Échéance +{L} h absente du run")
    return int(where[0])


def accumulate(P, leads, La, Lb):
    """
    Cumul sur [La, Lb] d'une grandeur cumulée depuis le début du run, P de forme (échéances, mailles).
    Si Lb dépasse la dernière échéance, le rythme des 6 dernières heures est prolongé.
    Renvoie (cumul >= 0, nombre d'heures prolongées).
    """
    Lmax = int(leads[-1])
    Pa = P[_index(leads, La)]
    if Lb <= Lmax:
        return np.maximum(P[_index(leads, Lb)] - Pa, 0.0), 0
    rate = (P[-1] - P[_index(leads, Lmax - 6)]) / 6.0
    Pb = P[-1] + np.maximum(rate, 0.0) * (Lb - Lmax)
    return np.maximum(Pb - Pa, 0.0), Lb - Lmax


def rain24(tot_prec, leads, win):
    """Pluie en mm (TOT_PREC cumulée en kg/m2 = mm)."""
    return accumulate(tot_prec, leads, win["La"], win["Lb"])


def snow24_from_accumulated(parts, leads, win):
    """Neige en cm à partir de cumuls de neige en équivalent eau (liste de tableaux, ex. SNOW_GSP et SNOW_CON)."""
    total = None
    extra = 0
    for P in parts:
        a, extra = accumulate(P, leads, win["La"], win["Lb"])
        total = a if total is None else total + a
    return total * SNOW_RATIO, extra


def snow24_derived(tot_prec, t2m_c, leads, win):
    """
    Neige estimée en cm : pour chaque heure de la journée, précipitation de l'heure x part de neige (1 jusqu'à +0,5 °C,
    0 à partir de +2,5 °C, linéaire entre les deux), converti en cm de neige (1 cm par mm d'eau). Heures manquantes en fin de journée : même rythme
    que les 6 dernières heures. Renvoie (cm, heures prolongées).
    """
    Lmax = int(leads[-1])
    last = min(win["Lb"], Lmax)
    total = np.zeros(tot_prec.shape[1])
    recent = []
    for L in range(win["La"] + 1, last + 1):
        i = _index(leads, L)
        dP = np.maximum(tot_prec[i] - tot_prec[i - 1], 0.0)
        f = np.clip((SNOW_T_ZERO - t2m_c[i]) / (SNOW_T_ZERO - SNOW_T_FULL), 0.0, 1.0)
        total += dP * f
        recent.append(dP * f)
    extra = max(win["Lb"] - Lmax, 0)
    if extra and recent:
        total += np.mean(recent[-6:], axis=0) * extra
    return total * SNOW_RATIO, extra


def gust24(vmax, u, v, leads, win):
    """
    Rafale maximale de la journée (m/s) par maille, et direction VERS laquelle souffle le vent (degrés, sens horaire
    depuis le nord) à l'heure de la rafale maximale. vmax peut être None : rafale estimée à partir du vent moyen.
    """
    Lmax = int(leads[-1])
    idx = [_index(leads, L) for L in range(win["La"] + 1, min(win["Lb"], Lmax) + 1)]
    uu, vv = u[idx], v[idx]
    G = vmax[idx] if vmax is not None else GUST_FACTOR_FALLBACK * np.hypot(uu, vv)
    k = np.argmax(G, axis=0)
    cols = np.arange(G.shape[1])
    bearing = (np.degrees(np.arctan2(uu[k, cols], vv[k, cols])) + 360.0) % 360.0
    return G.max(axis=0), bearing, uu[k, cols], vv[k, cols]

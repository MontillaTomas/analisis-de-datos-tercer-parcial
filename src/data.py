"""Carga de datos crudos e integración de alquileres con tablas de contexto."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_DIR, LOG_TARGET, OKRUG_MACRO_MAP, TARGET


def haversine_km(
    lat1: pd.Series | np.ndarray,
    lon1: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Calcula la distancia geodésica en kilómetros usando la fórmula de Haversine."""
    r_earth = 6371.0
    phi1, lam1, phi2, lam2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r_earth * np.arcsin(np.sqrt(a))


def load_rentals() -> pd.DataFrame:
    """Carga el CSV crudo de alquileres sin alterar valores originales."""
    return pd.read_csv(DATA_DIR / "rentals.csv")


def load_monthly() -> pd.DataFrame:
    """Carga el contexto distrital mensual sin modificar."""
    return pd.read_csv(DATA_DIR / "district_prices_monthly.csv")


def load_metro() -> pd.DataFrame:
    """Carga la tabla maestra de estaciones de metro."""
    return pd.read_csv(DATA_DIR / "metro_stations.csv")


def build_rentals_context(
    rentals: pd.DataFrame | None = None,
    monthly: pd.DataFrame | None = None,
    metro: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Integra alquileres con contexto distrital-mensual, metro y variables exploratorias.

    Valida unicidad de claves antes de hacer LEFT JOIN para asegurar preservación de filas.
    """
    rentals = load_rentals() if rentals is None else rentals.copy()
    monthly = load_monthly() if monthly is None else monthly
    metro = load_metro() if metro is None else metro

    if monthly.duplicated(["district", "year_month"]).any():
        raise ValueError("La clave (district, year_month) no es única en district_prices_monthly.csv")
    if metro.duplicated(["station_name"]).any():
        raise ValueError("La clave station_name no es única en metro_stations.csv")

    rentals["date_posted_dt"] = pd.to_datetime(rentals["date_posted"], errors="raise")
    rentals["year_month"] = rentals["date_posted_dt"].dt.strftime("%Y-%m")
    rentals["year_posted"] = rentals["date_posted_dt"].dt.year
    rentals["month_posted"] = rentals["date_posted_dt"].dt.month
    rentals[LOG_TARGET] = np.log1p(rentals[TARGET])
    rentals["floor_ratio"] = rentals["floor"] / rentals["total_floors"]
    rentals["building_age_at_post"] = rentals["year_posted"] - rentals["building_year"]
    rentals["macro_region"] = rentals["okrug"].map(OKRUG_MACRO_MAP).fillna("Otro")

    n0 = len(rentals)
    enr = rentals.merge(
        monthly,
        on=["district", "year_month"],
        how="left",
        suffixes=("", "_distmes"),
        indicator="_m_dist",
    )
    if len(enr) != n0 or (enr["_m_dist"] != "both").any():
        raise ValueError(f"Join mensual alteró cardinalidad o dejó filas sin match ({n0} -> {len(enr)})")
    enr = enr.drop(columns=["_m_dist", "okrug_distmes"], errors="ignore")

    enr = enr.merge(
        metro,
        left_on="metro_station",
        right_on="station_name",
        how="left",
        suffixes=("", "_metro"),
        indicator="_m_metro",
    )
    if len(enr) != n0 or (enr["_m_metro"] != "both").any():
        raise ValueError(f"Join metro alteró cardinalidad o dejó filas sin match ({n0} -> {len(enr)})")
    enr = (
        enr.drop(columns=["_m_metro", "station_name", "line"], errors="ignore")
        .rename(
            columns={
                "lat_metro": "station_lat",
                "lon_metro": "station_lon",
                "to_center_km_metro": "station_to_center_km",
            }
        )
    )

    enr["dist_to_station_km"] = haversine_km(
        enr["lat"], enr["lon"], enr["station_lat"], enr["station_lon"]
    )
    enr["station_age"] = 2026 - enr["year_opened"]
    enr["spread_dist"] = (
        enr["rent_per_sqm"] - enr["rental_price_per_sqm_monthly"]
    ) / enr["rental_price_per_sqm_monthly"]
    enr["price_to_rent_anios"] = enr["secondary_price_per_sqm"] / (
        enr["rental_price_per_sqm_monthly"] * 12.0
    )
    return enr

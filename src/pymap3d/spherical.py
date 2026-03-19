"""
Transformation of 3D coordinates between geocentric geodetic (latitude,
longitude, height) and geocentric spherical (spherical latitude, longitude,
radius).
"""

from __future__ import annotations

from .ellipsoid import Ellipsoid
from .mathfun import asin, atan2, cbrt, degrees, hypot, power, radians, sin, sqrt

__all__ = [
    "geodetic2spherical",
    "spherical2geodetic",
]


def geodetic2spherical(
    lat,
    lon,
    alt,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    point transformation from Geodetic of specified ellipsoid (default WGS-84)
    to geocentric spherical of the same ellipsoid

    Parameters
    ----------

    lat
           target geodetic latitude
    lon
           target geodetic longitude
    alt
         target altitude above geodetic ellipsoid (meters)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
          degrees input/output  (False: radians in/out)


    Returns
    -------

    Geocentric spherical (spherical latitude, longitude, radius

    lat
           target spherical latitude
    lon
           target longitude
    radius
         target distance to the geocenter (meters)

    based on:
    Vermeille, H., 2002. Direct transformation from geocentric coordinates to
    geodetic coordinates. Journal of Geodesy. 76. 451-454.
    doi:10.1007/s00190-002-0273-6
    """

    if ell is None:
        ell = Ellipsoid.from_name("wgs84")

    if deg:
        lat = radians(lat)
        lon = radians(lon)

    # Pre-compute to avoid repeated trigonometric functions
    sinlat = sin(lat)
    coslat = sqrt(1 - sinlat**2)

    # radius of curvature of the prime vertical section
    N = ell.semimajor_axis**2 / hypot(
        ell.semimajor_axis * coslat,
        ell.semiminor_axis * sinlat,
    )

    # Instead of computing X and Y, we only compute the projection on the XY
    # plane: xy_projection = sqrt( X**2 + Y**2 )
    xy_projection = (alt + N) * coslat
    z_cartesian = (alt + (1 - ell.eccentricity**2) * N) * sinlat
    radius = hypot(xy_projection, z_cartesian)
    slat = asin(z_cartesian / radius)

    if deg:
        slat = degrees(slat)
        lon = degrees(lon)

    return slat, lon, radius


def spherical2geodetic(lat, lon, radius, ell: (Ellipsoid | None)=None, deg:
    bool=True) ->tuple:
    """
    point transformation from geocentric spherical of specified ellipsoid
    (default WGS-84) to geodetic of the same ellipsoid

    Parameters
    ----------
    lat
           target spherical latitude
    lon
           target longitude
    radius
         target distance to the geocenter (meters)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
          degrees input/output  (False: radians in/out)

    Returns
    -------
    lat
           target geodetic latitude
    lon
           target geodetic longitude
    alt
         target altitude above geodetic ellipsoid (meters)

    based on:
    Vermeille, H., 2002. Direct transformation from geocentric coordinates to
    geodetic coordinates. Journal of Geodesy. 76. 451-454.
    doi:10.1007/s00190-002-0273-6
    """
    if ell is None:
        ell = Ellipsoid.from_name("wgs84")

    if deg:
        lat = radians(lat)
        lon = radians(lon)

    # Calculate Cartesian coordinates from spherical
    coslat = cos(lat)
    sinlat = sin(lat)
    
    x = radius * coslat * cos(lon)
    y = radius * coslat * sin(lon)
    z = radius * sinlat

    # Calculate longitude
    lon = atan2(y, x)

    # Calculate distance from Z-axis
    p = hypot(x, y)  # sqrt(x^2 + y^2)

    # Calculate geodetic latitude using Vermeille (2002) method
    # This is the direct transformation from geocentric to geodetic
    if p < ell.semimajor_axis:
        # For points within the ellipsoid (or close to it)
        q = ell.semimajor_axis**2 - ell.semiminor_axis**2
        q3 = q**3
        r1 = ell.semimajor_axis * radius
        r1p = r1 + p
        r1p_sq = r1p**2
        
        # Calculate theta (angle for the series expansion)
        theta = atan2(ell.semimajor_axis * z, ell.semiminor_axis * p)
        sintheta = sin(theta)
        costheta = cos(theta)
        
        # Calculate geodetic latitude using series expansion
        # This accounts for the ellipsoidal shape
        sinlat_geod = (z + q / ell.semiminor_axis * sintheta**3) / (radius - ell.eccentricity**2 * ell.semimajor_axis * sintheta**2 / r1p)
        sinlat_geod = cbrt(sinlat_geod + sqrt(1 + sinlat_geod**2) * abs(sinlat_geod))
        lat = atan2(sinlat_geod, sqrt(1 - sinlat_geod**2))
    else:
        # For points far from the ellipsoid or at high latitudes
        lat = atan2(z, p)

    # Calculate altitude (height above ellipsoid)
    # N is the radius of curvature in the prime vertical
    sinlat = sin(lat)
    coslat = sqrt(1 - sinlat**2)
    N = ell.semimajor_axis**2 / hypot(ell.semimajor_axis * coslat, ell.semiminor_axis * sinlat)
    
    # Altitude is the difference between radius and the surface of the ellipsoid at this latitude
    alt = p / coslat - N

    if deg:
        lat = degrees(lat)
        lon = degrees(lon)

    return lat, lon, alt

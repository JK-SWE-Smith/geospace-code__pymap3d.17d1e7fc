"""isometric latitude, meridian distance"""

from __future__ import annotations

try:
    from numpy import array, broadcast_arrays
except ImportError:
    pass

from math import pi, tau

from . import rcurve, rsphere
from .ellipsoid import Ellipsoid
from .latitude import (
    authalic2geodetic,
    geodetic2authalic,
    geodetic2isometric,
    geodetic2rectifying,
    rectifying2geodetic,
)
from .mathfun import atan2, cos, degrees, radians, sign, tan
from .utils import cart2sph, sph2cart

__all__ = [
    "loxodrome_inverse",
    "loxodrome_direct",
    "meridian_arc",
    "meridian_dist",
    "departure",
    "meanm",
]

COS_EPS = 1e-9


def meridian_dist(lat, ell: Ellipsoid | None = None, deg: bool = True) -> float:
    """
    Computes the ground distance on an ellipsoid from the equator to the input latitude.

    Parameters
    ----------
    lat : float
        geodetic latitude
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------
    dist : float
         distance (meters)
    """
    return meridian_arc(0.0, lat, ell, deg)


def meridian_arc(lat1, lat2, ell: Ellipsoid | None = None, deg: bool = True) -> float:
    """
    Computes the ground distance on an ellipsoid between two latitudes.

    Parameters
    ----------
    lat1, lat2 : float
        geodetic latitudes
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------
    dist : float
         distance (meters)
    """

    if deg:
        lat1, lat2 = radians(lat1), radians(lat2)

    rlat1 = geodetic2rectifying(lat1, ell, deg=False)
    rlat2 = geodetic2rectifying(lat2, ell, deg=False)

    return rsphere.rectifying(ell) * abs(rlat2 - rlat1)


def loxodrome_inverse(
    lat1,
    lon1,
    lat2,
    lon2,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple[float, float]:
    """
    computes the arc length and azimuth of the loxodrome
    between two points on the surface of the reference ellipsoid

    like Matlab distance('rh',...) and azimuth('rh',...)

    Parameters
    ----------

    lat1 : float
        geodetic latitude of first point
    lon1 : float
        geodetic longitude of first point
    lat2 : float
        geodetic latitude of second point
    lon2 : float
        geodetic longitude of second point
    ell : Ellipsoid, optional
         reference ellipsoid (default WGS84)
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------

    lox_s : float
        distance along loxodrome (meters)
    az12 : float
        azimuth of loxodrome (degrees/radians)

    Based on Deakin, R.E., 2010, 'The Loxodrome on an Ellipsoid', Lecture Notes,
    School of Mathematical and Geospatial Sciences, RMIT University, January 2010

    [1] Bowring, B.R., 1985, 'The geometry of the loxodrome on the
    ellipsoid', The Canadian Surveyor, Vol. 39, No. 3, Autumn 1985,
    pp.223-230.
    [2] Snyder, J.P., 1987, Map Projections-A Working Manual. U.S.
    Geological Survey Professional Paper 1395. Washington, DC: U.S.
    Government Printing Office, pp.15-16 and pp. 44-45.
    [3] Thomas, P.D., 1952, Conformal Projections in Geodesy and
    Cartography, Special Publication No. 251, Coast and Geodetic
    Survey, U.S. Department of Commerce, Washington, DC: U.S.
    Government Printing Office, p. 66.
    """

    if deg:
        lat1, lon1, lat2, lon2 = (
            radians(lat1),
            radians(lon1),
            radians(lat2),
            radians(lon2),
        )

    try:
        lat1, lon1, lat2, lon2 = broadcast_arrays(lat1, lon1, lat2, lon2)

    except NameError:
        pass

    # compute changes in isometric latitude and longitude between points
    disolat = geodetic2isometric(lat2, deg=False, ell=ell) - geodetic2isometric(
        lat1, deg=False, ell=ell
    )
    dlon = lon2 - lon1

    # compute azimuth
    az12 = atan2(dlon, disolat)
    aux = abs(cos(az12))

    # compute distance along loxodromic curve
    dist = meridian_arc(lat2, lat1, deg=False, ell=ell) / aux

    # straight east or west
    i = aux < COS_EPS
    try:
        dist[i] = departure(lon2[i], lon1[i], lat1[i], ell, deg=False)
    except (AttributeError, TypeError):
        if i:
            dist = departure(lon2, lon1, lat1, ell, deg=False)

    if deg:
        az12 = degrees(az12) % 360.0

    try:
        return dist.squeeze()[()], az12.squeeze()[()]
    except AttributeError:
        return dist, az12


def loxodrome_direct(
    lat1,
    lon1,
    rng,
    a12,
    ell: Ellipsoid | None = None,
    deg: bool = True,
) -> tuple:
    """
    Given starting lat, lon with arclength and azimuth, compute final lat, lon

    like Matlab reckon('rh', ...)
    except that "rng" in meters instead of "arclen" degrees of arc

    Parameters
    ----------
    lat1 : float
        inital geodetic latitude (degrees)
    lon1 : float
        initial geodetic longitude (degrees)
    rng : float
        ground distance (meters)
    a12 : float
        azimuth (degrees) clockwide from north.
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Results
    -------
    lat2 : float
        final geodetic latitude (degrees)
    lon2 : float
        final geodetic longitude (degrees)
    """

    if deg:
        lat1, lon1, a12 = radians(lat1), radians(lon1), radians(a12)

    a12 = a12 % tau

    try:
        lat1, rng, a12 = broadcast_arrays(lat1, rng, a12)
        if (abs(lat1) > pi / 2).any():
            raise ValueError("-90 <= latitude <= 90")
        if (rng < 0).any():
            raise ValueError("ground distance must be >= 0")
    except NameError:
        if abs(lat1) > pi / 2:
            raise ValueError("-90 <= latitude <= 90")
        if rng < 0:
            raise ValueError("ground distance must be >= 0")

    #   compute rectifying sphere latitude and radius
    reclat = geodetic2rectifying(lat1, ell, deg=False)

    # compute the new points
    cosaz = cos(a12)
    lat2 = (
        reclat + (rng / rsphere.rectifying(ell)) * cosaz
    )  # compute rectifying latitude
    lat2 = rectifying2geodetic(lat2, ell, deg=False)  # transform to geodetic latitude

    newiso = geodetic2isometric(lat2, ell, deg=False)
    iso = geodetic2isometric(lat1, ell, deg=False)

    # stability near singularities
    i = abs(cos(a12)) < COS_EPS
    dlon = tan(a12) * (newiso - iso)

    try:
        dlon[i] = (
            sign(pi - a12[i]) * rng[i] / rcurve.parallel(lat1[i], ell=ell, deg=False)
        )
    except (AttributeError, TypeError):
        if i:  # straight east or west
            dlon = sign(pi - a12) * rng / rcurve.parallel(lat1, ell=ell, deg=False)

    lon2 = lon1 + dlon

    if deg:
        lat2, lon2 = degrees(lat2), degrees(lon2)

    try:
        return lat2.squeeze()[()], lon2.squeeze()[()]
    except AttributeError:
        return lat2, lon2


def departure(lon1, lon2, lat, ell: Ellipsoid | None = None, deg: bool = True) -> float:
    """
    Computes the distance along a specific parallel between two meridians.

    like Matlab departure()

    Parameters
    ----------
    lon1, lon2 : float
        geodetic longitudes (degrees)
    lat : float
        geodetic latitude (degrees)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    dist: float
        ground distance (meters)
    """
    if deg:
        lon1, lon2, lat = radians(lon1), radians(lon2), radians(lat)

    return rcurve.parallel(lat, ell=ell, deg=False) * (abs(lon2 - lon1) % pi)


def meanm(lat, lon, ell: (Ellipsoid | None)=None, deg: bool=True) ->tuple:
    """
    Computes geographic mean for geographic points on an ellipsoid

    like Matlab meanm()

    Parameters
    ----------
    lat : sequence of float
        geodetic latitude (degrees)
    lon : sequence of float
        geodetic longitude (degrees)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
         degrees input/output  (False: radians in/out)

    Returns
    -------
    latbar, lonbar: float
        geographic mean latitude, longitude
    """
    # Get default ellipsoid if not provided
    if ell is None:
        ell = Ellipsoid()
    
    # Convert to radians if needed
    if deg:
        lat = radians(lat)
        lon = radians(lon)
    
    # Try to use numpy for array operations
    try:
        lat, lon = broadcast_arrays(lat, lon)
        lat = array(lat)
        lon = array(lon)
    except NameError:
        # Fall back to lists if numpy not available
        lat = array(lat)
        lon = array(lon)
    
    # Compute Cartesian coordinates on the ellipsoid
    # x = (N + h) * cos(lat) * cos(lon)
    # y = (N + h) * cos(lat) * sin(lon)
    # z = (N * (1 - e^2) + h) * sin(lat)
    # For points on the ellipsoid surface (h=0):
    # N = a / sqrt(1 - e^2 * sin^2(lat))
    # where e^2 = 2*f - f^2 = 1 - (b^2/a^2)
    
    # Get ellipsoid parameters
    a = ell.a  # semi-major axis
    e2 = ell.eccentricity_squared  # eccentricity squared
    
    # Compute radius of curvature in the prime vertical
    sin_lat = sin(lat)
    cos_lat = cos(lat)
    N = a / sqrt(1 - e2 * sin_lat * sin_lat)
    
    # Convert to Cartesian coordinates
    x = N * cos_lat * cos(lon)
    y = N * cos_lat * sin(lon)
    z = N * (1 - e2) * sin_lat
    
    # Compute mean Cartesian coordinates
    x_mean = x.mean()
    y_mean = y.mean()
    z_mean = z.mean()
    
    # Convert mean Cartesian back to geodetic
    # First compute the spherical coordinates
    p = sqrt(x_mean * x_mean + y_mean * y_mean)  # distance from z-axis
    lon_bar = atan2(y_mean, x_mean)
    
    # For latitude, we need the geodetic latitude
    # lat = atan2(z, p * (1 - e^2 * N / (N + h)))
    # For h = 0: lat = atan2(z * (1 + e2 * tan(lat)), p) is not quite right
    # We need to iterate or use a direct formula
    
    # Using the formula: tan(lat) = z / (p * (1 - e^2 * N / (N + h)))
    # For h = 0: tan(lat) = z / (p * (1 - e^2 * N / N)) = z / (p * (1 - e^2))
    # But this is for the authalic sphere or something else...
    
    # Actually, the correct formula for geodetic latitude from Cartesian:
    # lat = atan2(z + e2' * N * sin(lat), p) where e2' = e^2 / (1 - e^2)
    # This requires iteration, but we can use an approximation or the authalic approach
    
    # Simpler approach: use the authalic (equal-area) latitude
    # Convert to authalic latitude, compute mean, convert back
    
    # Actually, let's use a simpler iterative approach or the direct formula
    # Using: lat = atan2(z, p * (1 - e^2 * N / (N + h))) with h=0
    # But N depends on lat, so we need to solve iteratively
    
    # For the mean, we can use the authalic latitude approach which is simpler
    # Convert geodetic to authalic, average, convert back
    
    # Actually, let's use the simple approximation: 
    # geodetic latitude ≈ atan2(z, p) for small eccentricity
    # But for better accuracy, we iterate
    
    # Use the standard formula: lat = atan2(z, p * (1 - e^2 * N / (N + h)))
    # For h = 0: lat = atan2(z, p * (1 - e^2))
    # Wait, that's not quite right either...
    
    # Let me use the authalic latitude approach which is more robust
    # 1. Convert geodetic to authalic latitude
    # 2. Compute mean authalic latitude
    # 3. Convert mean authalic back to geodetic
    
    # Actually, the simplest robust method is to iterate
    # Start with geocentric latitude
    lat_geo = atan2(z_mean, p)  # geocentric latitude
    
    # Iterate to get geodetic latitude
    for _ in range(5):  # 5 iterations is usually enough
        sin_lat_geo = sin(lat_geo)
        N_geo = a / sqrt(1 - e2 * sin_lat_geo * sin_lat_geo)
        lat_geo = atan2(z_mean + e2 * N_geo * sin_lat_geo, p)
    
    lat_bar = lat_geo
    
    # Convert back to degrees if needed
    if deg:
        lat_bar = degrees(lat_bar)
        lon_bar = degrees(lon_bar)
    
    # Handle scalar vs array output
    try:
        return lat_bar.squeeze()[()], lon_bar.squeeze()[()]
    except (AttributeError, TypeError):
        return lat_bar, lon_bar

"""Line of sight intersection of space observer to ellipsoid"""

from __future__ import annotations

from math import nan, pi

try:
    from numpy import asarray
except ImportError:
    pass

from .aer import aer2enu
from .ecef import ecef2geodetic, enu2uvw, geodetic2ecef
from .ellipsoid import Ellipsoid
from .mathfun import sqrt

__all__ = ["lookAtSpheroid"]


def lookAtSpheroid(lat0, lon0, h0, az, tilt, ell: (Ellipsoid | None)=None,
    deg: bool=True) ->tuple:
    """
    Calculates line-of-sight intersection with Earth (or other ellipsoid) surface from above surface / orbit

    Parameters
    ----------

    lat0 : float
           observer geodetic latitude
    lon0 : float
           observer geodetic longitude
    h0 : float
        observer altitude (meters)  Must be non-negative since this function doesn't consider terrain
    az : float
        azimuth angle of line-of-sight, clockwise from North
    tilt : float
        tilt angle of line-of-sight with respect to local vertical (nadir = 0)
    ell : Ellipsoid, optional
          reference ellipsoid
    deg : bool, optional
          degrees input/output  (False: radians in/out)

    Results
    -------

    lat : float
           geodetic latitude where the line-of-sight intersects with the Earth ellipsoid
    lon : float
           geodetic longitude where the line-of-sight intersects with the Earth ellipsoid
    d : float
        slant range (meters) from starting point to intersect point

    Values will be NaN if the line of sight does not intersect.

    Algorithm based on https://medium.com/@stephenhartzell/satellite-line-of-sight-intersection-with-earth-d786b4a6a9b6 Stephen Hartzell
    """
    from math import cos, sin, sqrt, pi
    
    # Handle default ellipsoid
    if ell is None:
        ell = Ellipsoid()
    
    # Convert to radians if needed
    if deg:
        lat0_rad = lat0 * pi / 180
        lon0_rad = lon0 * pi / 180
        az_rad = az * pi / 180
        tilt_rad = tilt * pi / 180
    else:
        lat0_rad = lat0
        lon0_rad = lon0
        az_rad = az
        tilt_rad = tilt
    
    # Convert observer geodetic to ECEF
    x0, y0, z0 = geodetic2ecef(lat0, lon0, h0, ell, deg=False)
    
    # Calculate line-of-sight vector in ENU
    # East = sin(az) * cos(tilt)
    # North = cos(az) * cos(tilt)
    # Up = sin(tilt)
    e = sin(az_rad) * cos(tilt_rad)
    n = cos(az_rad) * cos(tilt_rad)
    u = sin(tilt_rad)
    
    # Convert ENU to ECEF direction vector
    dx, dy, dz = enu2uvw(e, n, u, lat0_rad, lon0_rad)
    
    # Ellipsoid parameters
    a = ell.a  # semi-major axis
    b = ell.b  # semi-minor axis
    
    # Solve quadratic equation for intersection of line with ellipsoid
    # Line: P(t) = (x0 + dx*t, y0 + dy*t, z0 + dz*t)
    # Ellipsoid: x²/a² + y²/a² + z²/b² = 1
    # Substituting: (x0 + dx*t)²/a² + (y0 + dy*t)²/a² + (z0 + dz*t)²/b² = 1
    # This gives: A*t² + B*t + C = 0
    
    A = (dx**2 + dy**2) / a**2 + dz**2 / b**2
    B = 2 * (x0 * dx / a**2 + y0 * dy / a**2 + z0 * dz / b**2)
    C = (x0**2 + y0**2) / a**2 + z0**2 / b**2 - 1
    
    # Calculate discriminant
    discriminant = B**2 - 4 * A * C
    
    # Check if there's an intersection
    if discriminant < 0:
        # No intersection
        return (nan, nan, nan)
    
    # Calculate the two possible solutions
    sqrt_disc = sqrt(discriminant)
    t1 = (-B - sqrt_disc) / (2 * A)
    t2 = (-B + sqrt_disc) / (2 * A)
    
    # We want the smallest positive t (closest intersection in the look direction)
    # The observer is above the ellipsoid, so we look for the intersection in the direction of the look vector
    if t1 > 0 and t2 > 0:
        t = min(t1, t2)
    elif t1 > 0:
        t = t1
    elif t2 > 0:
        t = t2
    else:
        # Intersection is behind the observer
        return (nan, nan, nan)
    
    # Calculate intersection point in ECEF
    xi = x0 + dx * t
    yi = y0 + dy * t
    zi = z0 + dz * t
    
    # Convert intersection point to geodetic
    lat, lon, hae = ecef2geodetic(xi, yi, zi, ell, deg=False)
    
    # Calculate slant range (distance from observer to intersection)
    d = sqrt((xi - x0)**2 + (yi - y0)**2 + (zi - z0)**2)
    
    # Convert lat/lon to degrees if needed
    if deg:
        lat = lat * 180 / pi
        lon = lon * 180 / pi
    
    return (lat, lon, d)

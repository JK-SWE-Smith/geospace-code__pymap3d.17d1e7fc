"""manipulations of sidereal time"""

from datetime import datetime
from math import tau
import sys
import logging

from .timeconv import str2dt

try:
    import astropy.units as u
    from astropy.coordinates import Longitude
    from astropy.time import Time
except ImportError:
    pass


__all__ = ["datetime2sidereal", "juliandate", "greenwichsrt"]


def datetime2sidereal(
    time: datetime, lon_radians: float, force_non_astropy: bool = False
):
    """
    Convert ``datetime`` to local sidereal time

    from D. Vallado "Fundamentals of Astrodynamics and Applications"


    time : datetime.datetime
        time to convert
    lon_radians : float
        longitude (radians)
    force_non_astropy : bool
        if True, force use of less accurate Numpy implementation even if Astropy is available

    Results
    -------

    tsr : float
        Local sidereal time
    """

    if isinstance(time, (tuple, list)):
        return [datetime2sidereal(t, lon_radians) for t in time]

    if "astropy" in sys.modules and not force_non_astropy:
        return datetime2sidereal_astropy(time, lon_radians)
    else:
        logging.debug(f"{__name__}: Vallado implementation")
        return datetime2sidereal_vallado(time, lon_radians)


def datetime2sidereal_astropy(t: datetime, lon_radians: float):
    """datetime to sidereal time using astropy
    see datetime2sidereal() for description
    """

    at = Time(t)
    tsr = at.sidereal_time(
        kind="apparent", longitude=Longitude(lon_radians, unit=u.radian)
    )
    return tsr.radian


def datetime2sidereal_vallado(t: datetime, lon_radians: float):
    """datetime to sidereal time using Vallado methods
    see datetime2sidereal() for description
    """

    jd = juliandate(str2dt(t))
    # Greenwich Sidereal time RADIANS
    gst = greenwichsrt(jd)
    # Algorithm 15 p. 188 rotate GST to LOCAL SIDEREAL TIME
    return gst + lon_radians


def juliandate(time: datetime):
    """
    Python datetime to Julian time (days since Jan 1, 4713 BCE)

    from D.Vallado Fundamentals of Astrodynamics and Applications p.187
     and J. Meeus Astronomical Algorithms 1991 Eqn. 7.1 pg. 61

    Parameters
    ----------

    time : datetime.datetime
        time to convert

    Results
    -------

    jd : float
        Julian date (days since Jan 1, 4713 BCE)
    """
    year = time.year
    month = time.month
    
    # Fractional part of the day (time of day)
    day = time.day + (time.hour + time.minute / 60.0 + time.second / 3600.0 + 
                      time.microsecond / 3600000000.0) / 24.0
    
    # Meeus Algorithm 7.1
    if month <= 2:
        year -= 1
        month += 12
    
    # Gregorian calendar correction
    A = year // 100
    B = 2 - A + A // 4
    
    # Julian Day Number
    jd = day + (153 * month - 457) // 5 + 365 * (year + 4716) + year // 4 - year // 100 + year // 400 + B - 1524.5
    
    return jd


def greenwichsrt(Jdate: float):
    """
    Convert Julian time to sidereal time

    D. Vallado Ed. 4

    Parameters
    ----------

    Jdate: float
        Julian date (since Jan 1, 4713 BCE)

    Results
    -------

    tsr : float
        Sidereal time
    """
    if isinstance(Jdate, (tuple, list)):
        return list(map(greenwichsrt, Jdate))

    # %% Vallado Eq. 3-42 p. 184, Seidelmann 3.311-1
    tUT1 = (Jdate - 2451545.0) / 36525.0

    # Eqn. 3-47 p. 188
    gmst_sec = (
        67310.54841
        + (876600 * 3600 + 8640184.812866) * tUT1
        + 0.093104 * tUT1**2
        - 6.2e-6 * tUT1**3
    )

    # 1/86400 and %(2*pi) implied by units of radians
    return gmst_sec * tau / 86400.0 % tau

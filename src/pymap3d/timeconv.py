"""convert strings to datetime"""

from __future__ import annotations

from datetime import datetime

try:
    import dateutil.parser
except ImportError:
    pass

__all__ = ["str2dt"]


def str2dt(time: (str | datetime)) ->datetime:
    """
    Converts times in string or list of strings to datetime(s)

    Parameters
    ----------

    time : str or datetime.datetime or numpy.datetime64

    Results
    -------

    t : datetime.datetime

    """
    if isinstance(time, datetime):
        return time
    
    if isinstance(time, str):
        # Try dateutil.parser first if available
        try:
            import dateutil.parser
            return dateutil.parser.parse(time)
        except ImportError:
            # Fall back to fromisoformat or common formats
            try:
                return datetime.fromisoformat(time)
            except ValueError:
                pass
            
            # Try common formats
            formats = [
                '%Y-%m-%d %H:%M:%S',
                '%Y-%m-%d',
                '%Y/%m/%d %H:%M:%S',
                '%Y/%m/%d',
                '%d-%m-%Y %H:%M:%S',
                '%d-%m-%Y',
                '%d/%m/%Y %H:%M:%S',
                '%d/%m/%Y',
            ]
            for fmt in formats:
                try:
                    return datetime.strptime(time, fmt)
                except ValueError:
                    continue
            raise ValueError(f"Unable to parse date string: {time}")
    
    raise TypeError(f"Expected str or datetime, got {type(time)}")

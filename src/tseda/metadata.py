import json
import re

# Metadata regexes
RE_SAMPLE_SET_NAME = re.compile(r"^(name|Name|population|Population)$")
RE_SAMPLE_NAME = re.compile(r"^(name|Name|SM)$")
RE_LONGITUDE = re.compile(r"^(longitude|Longitude|lng|long)$")
RE_LATITUDE = re.compile(r"^(latitude|Latitude|lat)$")


def decode_metadata(obj) -> dict:
    """Decode metadata from bytes to dict."""

    def _decode(obj):
        try:
            if isinstance(obj, bytes):
                obj = obj.decode()
            elif isinstance(obj, dict):
                obj = json.dumps(obj)
            else:
                obj = str(obj)
            return json.loads(obj)
        except json.JSONDecodeError:
            return None

    if not hasattr(obj, "metadata"):
        return _decode(obj)
    return _decode(obj.metadata)


def parse_metadata(obj, regex):
    """Retrieve metadata value pairs based on key regex."""
    md = decode_metadata(obj)
    if md is None:
        return
    key = list(filter(lambda x: regex.match(x), md.keys()))
    if len(key) >= 1:
        return md.get(key[0])
    return None


def parse_population():
    def _parse_population(cls):
        """Decorator to add population metadata parsing to a class."""

        slots = cls.__slots__

        def get_population(self):
            if "_name" in slots and getattr(self, "_name") is None:
                setattr(
                    self,
                    "_name",
                    parse_metadata(self.metadata, RE_SAMPLE_SET_NAME),
                )
            return self._name

        def set_population(self, population):
            self._name = population

        cls._name = None
        cls.name = property(get_population, set_population)
        return cls

    return _parse_population


def parse_individual():
    def _parse_individual(cls):
        """Decorator to add individual metadata parsing to a class."""

        slots = cls.__slots__

        def get_name(self):
            if "_name" in slots and getattr(self, "_name") is None:
                setattr(
                    self,
                    "_name",
                    parse_metadata(self.metadata, RE_SAMPLE_NAME),
                )
            return self._name

        def set_name(self, name):
            self._name = name

        def get_longitude(self):
            if "_longitude" in slots and getattr(self, "_longitude") is None:
                setattr(
                    self,
                    "_longitude",
                    parse_metadata(self.metadata, RE_LONGITUDE),
                )
            return self._longitude

        def get_latitude(self):
            if "_latitude" in slots and getattr(self, "_latitude") is None:
                setattr(
                    self,
                    "_latitude",
                    parse_metadata(self.metadata, RE_LATITUDE),
                )
            return self._latitude

        cls._name = None
        cls.name = property(get_name, set_name)
        cls._longitude = None
        cls.longitude = property(get_longitude)
        cls._latitude = None
        cls.latitude = property(get_latitude)
        return cls

    return _parse_individual

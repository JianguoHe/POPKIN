"""Resolve parameter placement from the same dataclass fields used at runtime."""

from dataclasses import MISSING, Field, dataclass, fields
from difflib import get_close_matches
from functools import cache
from pprint import pformat
from textwrap import fill
import re

from . import model_defaults
from ._fields import limits, type_label
from .controls_default import BSEConfig, EvolutionConfig, MilkyWayConfig, POPBINConfig, POPSINConfig, SSEConfig

MODES = (SSEConfig, BSEConfig, POPSINConfig, POPBINConfig)
GALACTIC_MODES = (POPSINConfig, POPBINConfig)


@dataclass(frozen=True)
class Parameter:
    """One declaration and the concrete constructors that accept it."""

    field: Field
    owner: type
    modes: tuple[type, ...]

    @property
    def name(self):
        return self.field.name

    @property
    def path(self):
        if self.owner is EvolutionConfig:
            return "evolution." + self.name
        if self.owner is MilkyWayConfig:
            return "milky_way." + self.name
        return self.name

    @property
    def default(self):
        f = self.field
        return f.default if f.default is not MISSING else f.default_factory()

    @property
    def type(self):
        return type_label(self.field)

    @property
    def choices(self):
        return self.field.metadata["choices"]

    @property
    def rules(self):
        meta = self.field.metadata
        rules = []
        bounds = " and ".join(f"{op} {n}" for op, n in limits(self.field))
        if bounds:
            rules.append("numeric values " + bounds)
        if meta["binary_only"]:
            rules.append("affects binary evolution only")
        return rules

    @property
    def default_text(self):
        if self.name == "evolution":
            return "EvolutionConfig()"
        if self.name == "milky_way":
            return "MilkyWayConfig()"
        return pformat(self.default, width=90, compact=True, sort_dicts=False)

    def example(self, mode=None, value=MISSING):
        """Build a valid constructor expression, including required sibling arguments."""
        if mode is None:
            mode = POPBINConfig if POPBINConfig in self.modes else self.modes[0]
        if mode not in self.modes:
            raise ValueError(f"{self.path} is unavailable on {mode.__name__}")
        if self.name == "milky_way" and value is MISSING:
            return f"{mode.__name__}(milky_way=MilkyWayConfig())"
        meta = self.field.metadata
        if value is MISSING:
            value = meta["example"]
        if value is MISSING:
            value = self.default
        literal = "EvolutionConfig()" if isinstance(value, EvolutionConfig) else repr(value)
        assignment = f"{self.name}={literal}"
        if self.owner is EvolutionConfig:
            assignment = f"evolution=EvolutionConfig({assignment})"
        elif self.owner is MilkyWayConfig:
            model = f"MilkyWayConfig({', '.join([*(f'{k}={v!r}' for k, v in (meta['context'] or {}).items()), assignment])})"
            return f"{mode.__name__}(milky_way={model})"
        args = []
        if mode is BSEConfig and self.name not in ("period", "sep"):
            args.append("period=1000.0")
        if self.name == "imf_scheme" and value in ("kroupa1993", "weisz2015"):
            mass_key = "m1_range" if mode is POPBINConfig else "m_range"
            args.append(f"{mass_key}=(0.1, 100.0)")
        if self.name == "binary_orbit_scheme" and value == "raghavan2010" and mode is POPBINConfig:
            args.append("m1_range=(0.75, 1.25)")
        if self.name == "binary_orbit_scheme" and value == "popkin2026" and mode is POPBINConfig:
            args.append("binary_mass_ratio_scheme='popkin2026'")
        if self.name == "binary_low_q_scheme" and value == "survey":
            args.extend(["binary_mass_ratio_scheme='popkin2026'", "binary_orbit_scheme='popkin2026'"])
        args.extend(f"{k}={v!r}" for k, v in (meta["context"] or {}).items())
        args.append(assignment)
        return f"{mode.__name__}({', '.join(args)})"


@cache
def parameters():
    """Group inherited fields by identity. Equal names can have distinct defaults."""
    declarations = {}
    for mode in MODES:
        for cls in (mode, EvolutionConfig):
            for f in fields(cls):
                if f not in declarations:
                    owner = next(c for c in cls.__mro__ if f.name in c.__annotations__)
                    declarations[f] = (owner, [])
                declarations[f][1].append(mode)
    items = [Parameter(f, owner, tuple(modes)) for f, (owner, modes) in declarations.items()]
    items.extend(Parameter(f, MilkyWayConfig, GALACTIC_MODES) for f in fields(MilkyWayConfig))
    return tuple(items)


def _mode(mode):
    if mode is None or mode in MODES:
        return mode
    for cls in MODES:
        if isinstance(mode, str) and mode.lower() in (cls.program, cls.__name__.lower()):
            return cls
    raise ValueError("Use mode='sse', 'bse', 'popsin' or 'popbin'.")


def _matches(name):
    return [p for p in parameters() if p.name == name or p.path == name]


def _suggest(name, *, include_choices=False):
    names = {p.name for p in parameters()}
    if include_choices:
        names.update(str(key) for p in parameters() for key in p.choices)
    closest = get_close_matches(name, sorted(names), n=1)
    return f" Did you mean {closest[0]!r}?" if closest else ""


def keyword_error(cls, name, value=MISSING):
    """Give the correct nesting or an alternative mode, even for inherited fields."""
    prefix = f"{cls.__name__} does not accept {name!r}."
    matches = _matches(name)
    if not matches:
        if name in model_defaults.__annotations__:
            return f"{prefix} This is an internal model input."
        return prefix + _suggest(name) + " Use popkin.search() to list parameters."
    p = matches[0]
    if not isinstance(value, (str, int, float, bool, type(None))) or len(repr(value)) > 80:
        value = MISSING
    if p.owner is EvolutionConfig:
        mode = cls if cls in p.modes else None
        return f"{prefix} Set it inside evolution, for example {p.example(mode, value)}."
    if p.owner is MilkyWayConfig:
        mode = cls if cls in p.modes else POPBINConfig
        return f"{prefix} Set it inside milky_way, for example {p.example(mode, value)}."
    if cls is MilkyWayConfig:
        mode = p.modes[0]
        return f"{prefix} Set it on {mode.__name__}, for example {p.example(mode, value)}."
    owners = ", ".join(dict.fromkeys(c.__name__ for item in matches for c in item.modes))
    return f"{prefix} Set it directly on {owners}, for example {p.example(value=value)}."


def describe(name: str, *, mode=None):
    """Explain a parameter or a named option and show the corresponding constructor."""
    selected = _mode(mode)
    name = name.strip()
    matches = _matches(name)
    option = MISSING
    if not matches:
        # An option such as mandel2020 can be used by more than one prescription.
        option = None if name == "None" else name
        matches = [item for item in parameters() if option in item.choices]
    if not matches:
        if name in model_defaults.__annotations__:
            print(f"{name} is an internal model input in config/model_defaults.py.")
            return
        raise ValueError(f"Unknown parameter or option {name!r}." + _suggest(name, include_choices=True))
    if selected:
        matches = [item for item in matches if selected in item.modes]
        if not matches:
            if option is not MISSING:
                raise ValueError(f"Option {name!r} is unavailable on {selected.__name__}")
            raise ValueError(keyword_error(selected, name))

    sections = []
    for item in matches:
        meta = item.field.metadata
        placement = ("inside evolution" if item.owner is EvolutionConfig else
                     "inside milky_way" if item.owner is MilkyWayConfig else "top level")
        lines = [
            f"{item.path}  ({item.type})",
            f"Defined in    {item.owner.__name__} ({placement})",
            "Available in  " + ", ".join(cls.__name__ for cls in item.modes),
            f"Default       {item.default_text}",
        ]
        if meta["unit"]:
            lines.append(f"Unit          {meta['unit']}")
        if item.rules:
            lines.append("Options       " + " / ".join(item.rules))
        if meta["baseline"] is not None:
            lines.append("Model values  " + pformat(meta["baseline"], width=92, compact=True, sort_dicts=False))
        lines.append(fill(item.field.doc, width=96, break_on_hyphens=False))
        for key, choice in item.choices.items():
            if option is not MISSING and key != option:
                continue
            mark = " (default)" if key == item.default else ""
            lines.append(f"  {key!r}{mark}")
            lines.append(fill(choice.doc, width=96, initial_indent="    ", subsequent_indent="    ",
                              break_on_hyphens=False))
            if choice.doi:
                lines.append(f"    DOI {choice.doi}")
        lines.append("Example       " + item.example(selected, option))
        sections.append("\n".join(lines))
    print("\n\n".join(sections))


def search(query: str = "", *, mode=None):
    """List matching parameter paths and modes. Omit the query to browse all fields."""
    selected = _mode(mode)
    words = query.lower().split()
    results = []
    for item in parameters():
        if selected and selected not in item.modes:
            continue
        meta = item.field.metadata
        labels = (item.path, item.owner.__name__, str(meta["unit"] or ""),
                  *(str(value) for value in item.choices), *(c.doi or "" for c in item.choices.values()))
        names = " ".join(labels).lower()
        text = " ".join([item.field.doc, *(c.doc for c in item.choices.values())])
        description = set(re.findall(r"[a-z0-9]+", text.lower()))
        if all(word in names or word in description for word in words):
            results.append(item)
    if not results:
        print(f"No matching parameters for {query!r}." + _suggest(query, include_choices=True))
        return
    print(f"{'Parameter path':<48} Available modes")
    for item in sorted(results, key=lambda p: (query.lower() not in p.name.lower(), p.path.lower())):
        modes = ", ".join(cls.program for cls in item.modes)
        print(f"{item.path:<48} {modes}")

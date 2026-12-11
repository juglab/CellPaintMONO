"""Generate the biological_channels/ and float32/ variants of the CellProfiler pipelines.

    python3 examples/cellprofiler_pipelines/make_variants.py [--check]

For every pipeline the CellProfiler runs use (see examples/cellprofiler_runs/plan.py)
this writes two copies next to this script:

  biological_channels/<experiment>/<name>.cppipe
      The published pipeline restricted to the channels MicroSplit unmixes. Every channel
      that was not unmixed (brightfield, digital phase contrast, and the fluorescent
      channels a batch did not unmix) is dropped: modules that only process a dropped
      channel are disabled, and the channel is removed from modules that handle several
      channels (CorrectIlluminationApply groups, image lists of the Measure modules).
      Exception: cpg0029 keeps its real Brightfield images (raw channel, the same file in
      both series). Used for the original images and for predictions saved as uint16.

  float32/<experiment>/<name>.cppipe
      The biological_channels pipeline with one ImageMath module per predicted channel right
      after LoadData: <name>Float32 * (1/65535) -> <name>, values clipped to [0, 1].
      CellProfiler divides uint16 images by 65535 when it loads them (LoadData "Rescale
      intensities?: Yes") but loads float32 images unchanged, so float32 predictions on the
      raw intensity scale need this step to match the original images. Downstream modules
      are untouched, so feature names are the same as in the biological_channels series.
      The LoadData CSV must name these images <name>Float32 (FileName_OrigDNAFloat32, ...).

  channels.json
      Per pipeline: predicted channels (rescaled in float32/), raw channels, dropped channels,
      so the runner can build matching LoadData CSVs.

Dropped channels are followed through the pipeline: an image produced only from dropped
images is dropped too (OrigLowZBF -> DownsampledLzBF -> IllumLzBF -> ...), and any
remaining reference to a dropped image in an enabled module is an error.

--check regenerates in memory and fails if a written file differs (for tests / CI).
Standard library only.
"""

import argparse
import copy
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = "/project/cell_paint_mono"
JUMP1 = PROJECT + "/2024_Chandrasekaran_NatureMethods/pipelines/2020_11_04_CPJUMP1"
CPG0029 = PROJECT + "/cpg0029-chroma-pilot/workspace/pipelines"
CPG0039 = PROJECT + "/cpg0039-garcia-fossa-livecellpainting/unicamp/workspace/pipelines"

SCALE = 1.0 / 65535
SUFFIX = "Float32"

# Channels MicroSplit did not unmix, as LoadData names them (Orig<channel>). cpg0029 names
# from the Phenix Index.idx.xml: Phase = "Digital Phase Contrast", Brightfield =
# "Brightfield high", Actin (Batch1, Batch3) = "PhenoVue 400LS" (no dye on those plates),
# 647 = "Alexa 647". cpg0029 keeps the real Brightfield images (RAW): brightfield features
# are in the authors' published profiles (DECISIONS 2026-11-18, 2026-11-27); phase, ch8
# Actin of Batch1/3 and 647 are not in the published profiles.
CPG0029_DROP = {
    "2023_05_15_Batch1": ["OrigPhase", "OrigActin"],
    "2023_05_17_Batch2": ["OrigPhase"],  # 6 unmixed channels incl. Actin
    "2023_05_17_Batch3": ["OrigPhase", "OrigActin"],
    "2023_08_02_Batch5": ["OrigPhase", "Orig647"],
}
CPG0029_RAW = ["OrigBrightfield"]
CPG0000_DROP = ["OrigBrightfield", "OrigHighZBF", "OrigLowZBF"]

# (experiment, output name, source pipeline, dropped channels, raw channels). Raw channels
# are kept but are real microscope images (uint16) in both series: not rescaled in float32/.
PIPELINES = [
    ("cpg0000", "illum", JUMP1 + "/illum_without_batchfile.cppipe", CPG0000_DROP, []),
    ("cpg0000", "analysis", JUMP1 + "/CPJUMP1_analysis_without_batchfile_406.cppipe", CPG0000_DROP, []),
    *[("cpg0029", batch + "_" + kind, "{}/{}/{}.cppipe".format(CPG0029, batch, kind), drop, CPG0029_RAW)
      for batch, drop in CPG0029_DROP.items() for kind in ("illum", "analysis")],
    ("cpg0036", "illum", HERE + "/cpg0036/cpg0036_illum.cppipe", [], []),
    ("cpg0036", "analysis", HERE + "/cpg0036/cpg0036_analysis.cppipe", [], []),
    ("cpg0039", "illum", HERE + "/cpg0039/cpg0039_illum.cppipe", [], []),
    ("cpg0039", "2022_06_07_DILI_analysis", CPG0039 + "/2022_06_07_DILI/analysis.cppipe", [], []),
    ("cpg0039", "2021_10_08_AgNPViability_analysis",
     CPG0039 + "/2021_10_08_AgNPViability/analysis.cppipe", [], []),
]

MODULE_RE = re.compile(r"^([A-Za-z0-9]+):\[module_num:(\d+)\|(.*)\]$")
# Settings naming one image the module reads / writes. "None" and "" mean unset.
INPUT_KEYS = ("Select the input image", "Select the first image", "Select the second image",
              "Select the image to save", "Select the illumination function",
              "Select the image with the desired dimensions")
LIST_KEYS = ("Select images to measure", "Select the images to measure")


class Module:
    def __init__(self, header):
        m = MODULE_RE.match(header)
        if not m:
            raise ValueError("not a module header: " + header[:80])
        self.name, self.attrs = m.group(1), m.group(3)
        self.settings = []  # [key, value]

    @property
    def enabled(self):
        return "enabled:True" in self.attrs

    def disable(self):
        self.attrs = self.attrs.replace("enabled:True", "enabled:False")

    def render(self, num):
        lines = ["{}:[module_num:{}|{}]".format(self.name, num, self.attrs)]
        lines += ["    {}:{}".format(k, v) for k, v in self.settings]
        return "\n".join(lines)


def parse(text):
    header, modules = [], []
    for line in text.split("\n"):
        if MODULE_RE.match(line):
            modules.append(Module(line))
        elif line.startswith("    ") and modules:
            key, _, value = line[4:].partition(":")
            modules[-1].settings.append([key, value])
        elif line.strip() and not modules:
            header.append(line)
        elif line.strip():
            raise ValueError("unexpected line: " + line[:80])
    return header, modules


def render(header, modules, ending="\n"):
    header = [re.sub(r"^ModuleCount:\d+$", "ModuleCount:{}".format(len(modules)), h) for h in header]
    body = "\n\n".join(m.render(i + 1) for i, m in enumerate(modules))
    return "\n".join(header) + "\n\n" + body + ending


def is_image(value):
    return value not in ("", "None", "Do not use")


def inputs(module):
    return [v for k, v in module.settings if k in INPUT_KEYS and is_image(v)]


def outputs(module):
    # Only the main output: optional extras such as CorrectIlluminationCalculate's
    # "Name the averaged image" share placeholder names across modules and are not kept.
    return [v for k, v in module.settings if k == "Name the output image" and is_image(v)]


def drop_channels(modules, drop, where):
    """Disable or edit modules so no enabled module uses an image in `drop` (modified in place).
    Returns a log of the changes."""
    dropped, log = set(drop), []
    for i, mod in enumerate(modules, 1):
        if not mod.enabled:
            continue
        if mod.name == "CorrectIlluminationApply":
            # Groups of 4 settings (input, output, illum function, method) + 2 trailing.
            body, tail = mod.settings[:-2], mod.settings[-2:]
            if len(body) % 4 or any(body[j][0] != "Select the input image" for j in range(0, len(body), 4)):
                raise SystemExit("{}: unexpected CorrectIlluminationApply layout in module {}".format(where, i))
            kept = []
            for j in range(0, len(body), 4):
                group = body[j:j + 4]
                if group[0][1] in dropped:
                    dropped.add(group[1][1])
                    log.append("module {} CorrectIlluminationApply: removed {} -> {}".format(i, group[0][1], group[1][1]))
                else:
                    kept += group
            if not kept:
                mod.disable()
                log.append("module {} CorrectIlluminationApply: disabled (no channel left)".format(i))
            mod.settings = kept + tail
            continue
        for setting in mod.settings:
            if setting[0] in LIST_KEYS:
                names = [n.strip() for n in setting[1].split(",") if n.strip()]
                kept = [n for n in names if n not in dropped]
                if kept != names:
                    if not kept:
                        raise SystemExit("{}: module {} {} would measure no image".format(where, i, mod.name))
                    setting[1] = ", ".join(kept)
                    log.append("module {} {}: removed {} from '{}'".format(
                        i, mod.name, ", ".join(n for n in names if n in dropped), setting[0]))
        ins = inputs(mod)
        hit = [n for n in ins if n in dropped]
        if hit and len(hit) < len(ins):
            raise SystemExit("{}: module {} {} mixes dropped {} and kept {}".format(
                where, i, mod.name, hit, [n for n in ins if n not in dropped]))
        if hit:
            mod.disable()
            dropped.update(outputs(mod))
            log.append("module {} {}: disabled ({})".format(i, mod.name, ", ".join(hit)))
    # Catch-all: no enabled module may still name a dropped image.
    pattern = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, sorted(dropped))) + r")(?![A-Za-z0-9_])")
    for i, mod in enumerate(modules, 1):
        if mod.enabled and dropped:
            for key, value in mod.settings:
                if pattern.search(value):
                    raise SystemExit("{}: module {} {} still uses a dropped image: {}:{}".format(
                        where, i, mod.name, key, value[:120]))
    return log


def loaded_images(modules):
    """Images read but never produced by an enabled module: the LoadData images."""
    produced, read = set(), []
    for mod in modules:
        if not mod.enabled or mod.name == "LoadData":
            continue
        for name in inputs(mod) + [n.strip() for k, v in mod.settings if k in LIST_KEYS
                                   for n in v.split(",") if n.strip()]:
            if name not in produced and name not in read:
                read.append(name)
        produced.update(outputs(mod))
    return read


def image_math(template_attrs, source, target):
    mod = Module("ImageMath:[module_num:0|{}]".format(template_attrs))
    mod.settings = [list(kv) for kv in [
        ("Operation", "None"),
        ("Raise the power of the result by", "1.0"),
        ("Multiply the result by", "1.0"),
        ("Add to result", "0.0"),
        ("Set values less than 0 equal to 0?", "Yes"),
        ("Set values greater than 1 equal to 1?", "Yes"),
        ("Replace invalid values with 0?", "Yes"),
        ("Ignore the image masks?", "No"),
        ("Name the output image", target),
        ("Image or measurement?", "Image"),
        ("Select the first image", source),
        ("Multiply the first image by", repr(SCALE)),
        ("Measurement", ""),
        ("Image or measurement?", "Image"),
        ("Select the second image", ""),
        ("Multiply the second image by", "1.0"),
        ("Measurement", ""),
    ]]
    return mod


LOADER_MEASUREMENTS = ("FileName", "PathName", "URL", "MD5Digest", "Scaling", "Height", "Width",
                       "Series", "Frame")


def fix_export_list(modules, channels, shift, where):
    """ExportToSpreadsheet with a fixed measurement list (cpg0036): the loader measurements
    of a scaled channel are now recorded under <name>Float32, and per-module columns
    (ExecutionTime_NN<Module>, ModuleError_NN<Module>) move down by `shift`."""
    loader = re.compile(r"^(Image\|(?:{})_)({})$".format("|".join(LOADER_MEASUREMENTS),
                                                       "|".join(map(re.escape, channels))))
    numbered = re.compile(r"^(Image\|(?:ExecutionTime|ModuleError)_)(\d+)(\w+)$")
    for i, mod in enumerate(modules, 1):
        if mod.name != "ExportToSpreadsheet" or not mod.enabled:
            continue
        values = dict(mod.settings)
        if values.get("Select the measurements to export") != "Yes":
            continue
        for setting in mod.settings:
            if setting[0] != "Press button to select measurements":
                continue
            entries = []
            for entry in setting[1].split(","):
                m = numbered.match(entry)
                if m and int(m.group(2)) > 1:
                    entry = "{}{:02d}{}".format(m.group(1), int(m.group(2)) + shift, m.group(3))
                entry = loader.sub(r"\1\2" + SUFFIX, entry)
                entries.append(entry)
            setting[1] = ",".join(entries)


def add_scaling(modules, channels, where=""):
    """New module list with one ImageMath per channel right after LoadData."""
    if modules[0].name != "LoadData":
        raise SystemExit("first module is {}, expected LoadData".format(modules[0].name))
    rescale = dict(modules[0].settings).get("Rescale intensities?")
    if rescale != "Yes":
        raise SystemExit("LoadData 'Rescale intensities?' is {!r}, expected Yes".format(rescale))
    attrs = ("svn_version:'Unknown'|variable_revision_number:5|show_window:False|"
             "notes:['Float32 prediction on the raw intensity scale divided by 65535, as "
             "CellProfiler does for uint16 images (examples/cellprofiler_pipelines/make_variants.py).']|"
             "batch_state:array([], dtype=uint8)|enabled:True|wants_pause:False")
    scaled = [image_math(attrs, name + SUFFIX, name) for name in channels]
    rest = [copy.deepcopy(m) for m in modules[1:]]
    fix_export_list(rest, channels, len(scaled), where)
    return modules[:1] + scaled + rest


def build(source, drop, raw_channels, where):
    with open(source, newline="") as handle:
        raw = handle.read()
    newline = "\r\n" if "\r\n" in raw else "\n"  # some published pipelines use CRLF
    text = raw.replace("\r\n", "\n")
    header, modules = parse(text)
    ending = text[len(text.rstrip("\n")):] or "\n"  # keep the source's trailing newlines
    log = drop_channels(modules, drop, where)
    if drop and any(m.enabled and m.name == "ExportToSpreadsheet"
                    and dict(m.settings).get("Select the measurements to export") == "Yes" for m in modules):
        raise SystemExit(where + ": fixed ExportToSpreadsheet list with dropped channels is not handled")
    if any(m.enabled and dict(m.settings).get("Calculate metrics for which images?") == "All loaded images"
           for m in modules):
        raise SystemExit(where + ": a MeasureImageQuality module measures 'All loaded images'")
    loaded = [n for n in loaded_images(modules) if not n.startswith("Illum")]
    missing = [n for n in raw_channels if n not in loaded]
    if missing:
        raise SystemExit("{}: raw channels {} are not used by the pipeline".format(where, missing))
    predicted = [n for n in loaded if n not in raw_channels]
    bio = render(header, modules, ending).replace("\n", newline)
    f32 = render(header, add_scaling(modules, predicted, where), ending).replace("\n", newline)
    return bio, f32, predicted, log


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if a written file is out of date")
    args = parser.parse_args()

    outputs_, manifest = {}, {}
    for experiment, name, source, drop, raw_channels in PIPELINES:
        where = "{}/{}".format(experiment, name)
        bio, f32, channels, log = build(source, drop, raw_channels, where)
        rel = "{}/{}.cppipe".format(experiment, name)
        outputs_["biological_channels/" + rel] = bio
        outputs_["float32/" + rel] = f32
        manifest[rel] = dict(source=source, predicted_channels=channels, raw_channels=raw_channels,
                             dropped_channels=drop, float32_load_names=[c + SUFFIX for c in channels])
        print("{}: predicted {}; raw {}; drops {}".format(
            where, ", ".join(channels), ", ".join(raw_channels) or "-", ", ".join(drop) or "-"))
        for line in log:
            print("    " + line)
    outputs_["channels.json"] = json.dumps(manifest, indent=2) + "\n"

    stale = []
    for rel, text in outputs_.items():
        path = os.path.join(HERE, rel)
        if args.check:
            if not os.path.isfile(path) or open(path, newline="").read() != text:
                stale.append(rel)
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="") as handle:
            handle.write(text)
    if stale:
        sys.exit("out of date (run make_variants.py): " + ", ".join(stale))
    print("{} {} files".format("checked" if args.check else "wrote", len(outputs_)))


if __name__ == "__main__":
    main()

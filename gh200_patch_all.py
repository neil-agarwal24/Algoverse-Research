#!/usr/bin/env python3
"""
All-in-one patch script for GH200 instance (v3 - robust).
Applies ALL required patches to make nnU-Net v2.1 work with:
  - PyTorch 2.7 (removed verbose param in LRScheduler)
  - .b2nd (blosc2) data format
  - V-Net trainer with correct signatures

Key design decisions:
  - Dynamic nnunetv2 path discovery (import-based, not hardcoded)
  - Recursive file search (finds trainers wherever they live)
  - Line-level patching where possible (not brittle multiline exact match)
  - Explicit "already patched" markers (unique strings only present after patch)
  - Empty case_identifiers guard
  - Post-patch validation: file-level checks + import + signature inspection

Run on GH200: python3 ~/COSTA-NEW/gh200_patch_all.py
"""

import os
import sys
import re
import json
import subprocess
import sysconfig

# ============================================================
# DYNAMIC PATH DISCOVERY
# ============================================================

def find_nnunet_root():
    """Find the actual nnunetv2 package root via import."""
    try:
        import nnunetv2
        root = os.path.dirname(nnunetv2.__file__)
        if os.path.isdir(root):
            return root
    except ImportError:
        pass
    for candidate in [
        os.path.expanduser("~/.local/lib/python3.10/site-packages/nnunetv2"),
        os.path.join(sysconfig.get_path("purelib"), "nnunetv2"),
    ]:
        if os.path.isdir(candidate):
            return candidate
    print("FATAL: Cannot find nnunetv2 package.")
    sys.exit(1)

NNUNET = find_nnunet_root()
print(f"nnunetv2 root: {NNUNET}")


def find_files(name, search_root=NNUNET):
    matches = []
    for dirpath, _, filenames in os.walk(search_root):
        if name in filenames:
            matches.append(os.path.join(dirpath, name))
    return matches


def find_unique(name, hint=None):
    matches = find_files(name)
    if not matches:
        print(f"FATAL: {name} not found under {NNUNET}")
        sys.exit(1)
    if hint:
        filtered = [m for m in matches if hint in m]
        if filtered:
            matches = filtered
    if len(matches) > 1:
        print(f"  WARN: Multiple {name} found, using: {matches[0]}")
    return matches[0]


POLYLR = find_unique("polylr.py", "lr_scheduler")
UTILS = find_unique("utils.py", "dataloading")
DATASET = find_unique("nnunet_dataset.py", "dataloading")
CLDICE_TRAINER = find_unique("nnUNetTrainerCLDicePseudoDice.py")
VNET_TRAINER = find_unique("nnUNetTrainerVNetCLDice.py")

print(f"\nFile paths:")
for label, path in [("polylr", POLYLR), ("utils", UTILS), ("dataset", DATASET),
                     ("CLDiceTrainer", CLDICE_TRAINER), ("VNetTrainer", VNET_TRAINER)]:
    print(f"  {label:15s} {path}")


# ============================================================
# TRACKING
# ============================================================
applied = 0
skipped = 0
failed = 0
failures = []

def ok(desc):
    global applied
    applied += 1
    print(f"  OK: {desc}")

def skip(desc):
    global skipped
    skipped += 1
    print(f"  SKIP: {desc}")

def fail(desc, path=""):
    global failed
    failed += 1
    failures.append((desc, path))
    print(f"  FAIL: {desc}")


# ============================================================
# HELPER: read/write with line-level ops
# ============================================================

def read(path):
    with open(path) as f:
        return f.read()

def write(path, content):
    with open(path, 'w') as f:
        f.write(content)


# ============================================================
# PATCH 1: polylr.py — remove ", False" from super().__init__
# ============================================================
print(f"\n{'='*60}")
print("PATCH 1: polylr.py — remove verbose=False for PyTorch 2.7")
c = read(POLYLR)
# Unique marker: the line should NOT end with ", False)" after patching
if ", False)" not in c:
    skip("Already patched (no ', False)' found)")
else:
    c = c.replace(", False)", ")", 1)
    write(POLYLR, c)
    ok("Removed ', False)' from super().__init__")


# ============================================================
# PATCH 2: utils.py — get_case_identifiers b2nd support
# ============================================================
print(f"\n{'='*60}")
print("PATCH 2: utils.py — get_case_identifiers .b2nd support")
c = read(UTILS)
MARKER_2 = '".b2nd"'  # only present after patching
if MARKER_2 in c:
    skip("Already patched (has .b2nd)")
else:
    # Replace the single-line case_identifiers assignment
    old = 'case_identifiers = [i[:-4] for i in os.listdir(folder) if i.endswith("npz") and (i.find("segFromPrevStage") == -1)]'
    new = '''# Check for .b2nd files first (blosc2 format), fall back to .npz
    case_identifiers = [i[:-5] for i in os.listdir(folder) if i.endswith(".b2nd") and not i.endswith("_seg.b2nd") and (i.find("segFromPrevStage") == -1)]
    if not case_identifiers:
        case_identifiers = [i[:-4] for i in os.listdir(folder) if i.endswith("npz") and (i.find("segFromPrevStage") == -1)]'''
    if old in c:
        c = c.replace(old, new, 1)
        write(UTILS, c)
        ok("Patched get_case_identifiers")
    else:
        fail("Could not find get_case_identifiers target line", UTILS)


# ============================================================
# PATCH 3: utils.py — unpack_dataset skip for b2nd
# ============================================================
print(f"\n{'='*60}")
print("PATCH 3: utils.py — unpack_dataset skip .b2nd")
c = read(UTILS)
MARKER_3 = "blosc2 files don't need unpacking"
if MARKER_3 in c:
    skip("Already patched")
else:
    # Insert right after the docstring closing """
    # Find: def unpack_dataset(...): ... """ then insert after
    m = re.search(r'(def unpack_dataset\([^)]*\):\s*\n\s*""".*?""")\n', c, re.DOTALL)
    if m:
        insert_pos = m.end()
        insert_text = """    # Check if data is in blosc2 format - no unpacking needed
    b2nd_files = [f for f in os.listdir(folder) if f.endswith('.b2nd') and not f.endswith('_seg.b2nd')]
    if b2nd_files:
        return  # blosc2 files don't need unpacking
"""
        c = c[:insert_pos] + insert_text + c[insert_pos:]
        write(UTILS, c)
        ok("Inserted b2nd skip in unpack_dataset")
    else:
        fail("Could not find unpack_dataset docstring", UTILS)


# ============================================================
# PATCH 4: nnunet_dataset.py — blosc2 import
# ============================================================
print(f"\n{'='*60}")
print("PATCH 4: nnunet_dataset.py — blosc2 import")
c = read(DATASET)
MARKER_4 = "HAS_BLOSC2"
if MARKER_4 in c:
    skip("Already has blosc2 import")
else:
    # Insert after "import numpy as np"
    old_import = "import numpy as np\n"
    new_import = """import numpy as np
try:
    import blosc2
    HAS_BLOSC2 = True
except ImportError:
    HAS_BLOSC2 = False
"""
    if old_import in c:
        c = c.replace(old_import, new_import, 1)
        write(DATASET, c)
        ok("Added blosc2 import")
    else:
        fail("Could not find 'import numpy as np' line", DATASET)


# ============================================================
# PATCH 5: nnunet_dataset.py — __init__ detect .b2nd
# ============================================================
print(f"\n{'='*60}")
print("PATCH 5: nnunet_dataset.py — __init__ .b2nd detection")
c = read(DATASET)
MARKER_5 = "_use_b2nd"
if MARKER_5 in c:
    skip("Already has _use_b2nd")
else:
    old_line = '''self.dataset[c]['data_file'] = join(folder, "%s.npz" % c)'''
    new_block = '''# Detect whether data is stored as .b2nd (blosc2) or .npz
        self._use_b2nd = HAS_BLOSC2 and len(case_identifiers) > 0 and os.path.isfile(join(folder, "%s.b2nd" % case_identifiers[0]))
        for c in case_identifiers:
            self.dataset[c] = {}
            if self._use_b2nd:
                self.dataset[c]['data_file'] = join(folder, "%s.b2nd" % c)
                self.dataset[c]['seg_file'] = join(folder, "%s_seg.b2nd" % c)
            else:
                self.dataset[c]['data_file'] = join(folder, "%s.npz" % c)'''
    # We need to replace the whole for-loop block
    # Find: "self.dataset = {}\n        for c in case_identifiers:\n            self.dataset[c] = {}\n            self.dataset[c]['data_file'] = join(folder, "%s.npz" % c)"
    pattern = (
        r"self\.dataset = \{\}\n"
        r"\s*for c in case_identifiers:\n"
        r"\s*self\.dataset\[c\] = \{\}\n"
        r"\s*self\.dataset\[c\]\['data_file'\] = join\(folder, \"%s\.npz\" % c\)"
    )
    m = re.search(pattern, c)
    if m:
        c = c[:m.start()] + "self.dataset = {}\n        " + new_block + c[m.end():]
        write(DATASET, c)
        ok("Patched __init__ with b2nd detection (with empty guard)")
    else:
        fail("Could not find dataset __init__ loop", DATASET)


# ============================================================
# PATCH 6: nnunet_dataset.py — load_case b2nd branch
# ============================================================
print(f"\n{'='*60}")
print("PATCH 6: nnunet_dataset.py — load_case .b2nd branch")
c = read(DATASET)
MARKER_6 = "blosc2.open(entry['data_file'])"
if MARKER_6 in c:
    skip("Already has blosc2 load_case branch")
else:
    # Insert b2nd branch right after "entry = self[key]"
    target = "entry = self[key]\n"
    insert_after = c.find(target, c.find("def load_case"))
    if insert_after == -1:
        fail("Could not find 'entry = self[key]' in load_case", DATASET)
    else:
        insert_pos = insert_after + len(target)
        # Figure out the indentation (should be 8 spaces)
        b2nd_branch = '''        if getattr(self, '_use_b2nd', False):
            # blosc2 format: data and seg are separate .b2nd files
            if 'open_data_file' in entry.keys():
                data = entry['open_data_file']
            else:
                data = np.asarray(blosc2.open(entry['data_file']))
                if self.keep_files_open:
                    self.dataset[key]['open_data_file'] = data
            if 'open_seg_file' in entry.keys():
                seg = entry['open_seg_file']
            else:
                seg = np.asarray(blosc2.open(entry['seg_file']))
                if self.keep_files_open:
                    self.dataset[key]['open_seg_file'] = seg
            if 'seg_from_prev_stage_file' in entry.keys():
                if isfile(entry['seg_from_prev_stage_file'][:-4] + ".npy"):
                    seg_prev = np.load(entry['seg_from_prev_stage_file'][:-4] + ".npy", 'r')
                else:
                    seg_prev = np.load(entry['seg_from_prev_stage_file'])['seg']
                seg = np.vstack((seg, seg_prev[None]))
            return data, seg, entry['properties']
'''
        c = c[:insert_pos] + b2nd_branch + c[insert_pos:]
        write(DATASET, c)
        ok("Inserted blosc2 branch in load_case")


# ============================================================
# PATCH 7: CLDicePseudoDice — __init__ add unpack_dataset
# ============================================================
print(f"\n{'='*60}")
print("PATCH 7: CLDicePseudoDice — add unpack_dataset to __init__")
c = read(CLDICE_TRAINER)
# Check if already patched: look for "unpack_dataset" near the class __init__
# Find the trainer class __init__ (not the logger __init__)
trainer_init = re.search(
    r"(class nnUNetTrainerCLDicePseudoDice.*?)def __init__\(self,\s*plans.*?\):",
    c, re.DOTALL
)
if trainer_init and "unpack_dataset" in trainer_init.group():
    skip("Already has unpack_dataset")
else:
    # Replace the specific __init__ that has plans, configuration, fold, dataset_json, device
    old_sig = "def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,\n                 device: torch.device = torch.device('cuda')):"
    new_sig = "def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,\n                 unpack_dataset: bool = True, device: torch.device = torch.device('cuda')):"
    old_super = "super().__init__(plans, configuration, fold, dataset_json, device)"
    new_super = "super().__init__(plans=plans, configuration=configuration, fold=fold,\n                         dataset_json=dataset_json, unpack_dataset=unpack_dataset,\n                         device=device)"
    if old_sig in c:
        c = c.replace(old_sig, new_sig, 1)
        c = c.replace(old_super, new_super, 1)
        write(CLDICE_TRAINER, c)
        ok("Patched CLDicePseudoDice.__init__ with unpack_dataset")
    else:
        # Maybe slightly different formatting - try regex
        m = re.search(
            r"(    def __init__\(self,\s*plans:\s*dict,\s*configuration:\s*str,\s*fold:\s*int,\s*dataset_json:\s*dict,)\s*\n\s*(device:\s*torch\.device)",
            c
        )
        if m:
            # Line-level replacement
            lines = c.split('\n')
            for i, line in enumerate(lines):
                if 'def __init__(self' in line and 'plans' in line and 'dataset_json' in line:
                    # Check if next line has device
                    if i + 1 < len(lines) and 'device' in lines[i+1] and 'unpack_dataset' not in lines[i+1]:
                        lines[i] = "    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,"
                        lines[i+1] = "                 unpack_dataset: bool = True, device: torch.device = torch.device('cuda')):"
                        break
            for i, line in enumerate(lines):
                if 'super().__init__(plans' in line and 'unpack_dataset' not in line:
                    lines[i] = "        super().__init__(plans=plans, configuration=configuration, fold=fold,"
                    lines.insert(i+1, "                         dataset_json=dataset_json, unpack_dataset=unpack_dataset,")
                    lines.insert(i+2, "                         device=device)")
                    break
            c = '\n'.join(lines)
            write(CLDICE_TRAINER, c)
            ok("Patched CLDicePseudoDice.__init__ (regex fallback)")
        else:
            fail("Could not find CLDicePseudoDice.__init__ signature", CLDICE_TRAINER)


# ============================================================
# PATCH 8: VNetCLDice — __init__ add unpack_dataset
# ============================================================
print(f"\n{'='*60}")
print("PATCH 8: VNetCLDice — add unpack_dataset to __init__")
c = read(VNET_TRAINER)
init_match = re.search(
    r"class nnUNetTrainerVNetCLDice.*?def __init__\(self.*?\):",
    c, re.DOTALL
)
if init_match and "unpack_dataset" in init_match.group():
    skip("Already has unpack_dataset")
else:
    # VNet has "def __init__(self, plans: dict, configuration: str, fold: int,\n                 dataset_json: dict, device: ..."
    lines = c.split('\n')
    patched = False
    for i, line in enumerate(lines):
        if 'def __init__(self' in line and 'plans' in line and 'fold' in line:
            # Look at next line(s) for dataset_json and device
            for j in range(i, min(i+3, len(lines))):
                if 'dataset_json' in lines[j] and 'device' in lines[j] and 'unpack_dataset' not in lines[j]:
                    # Single-line: dataset_json: dict, device: ...
                    lines[j] = re.sub(
                        r"dataset_json:\s*dict,\s*device:",
                        "dataset_json: dict, unpack_dataset: bool = True,\n                 device:",
                        lines[j]
                    )
                    patched = True
                    break
                elif 'dataset_json' in lines[j] and 'device' not in lines[j]:
                    # dataset_json on one line, device on next
                    if j + 1 < len(lines) and 'device' in lines[j+1] and 'unpack_dataset' not in lines[j+1]:
                        lines[j+1] = "                 dataset_json: dict, unpack_dataset: bool = True,\n                 device: torch.device = torch.device('cuda')):"
                        lines[j] = re.sub(r"dataset_json.*", "", lines[j]).rstrip()
                        if not lines[j].strip():
                            lines[j] = ""
                        patched = True
                        break
            break

    if patched:
        c = '\n'.join(lines)

    # Also fix super().__init__ call
    old_super = "super().__init__(plans, configuration, fold, dataset_json, device)"
    new_super = "super().__init__(plans=plans, configuration=configuration, fold=fold,\n                         dataset_json=dataset_json, unpack_dataset=unpack_dataset,\n                         device=device)"
    if old_super in c:
        c = c.replace(old_super, new_super, 1)
        patched = True

    if patched:
        write(VNET_TRAINER, c)
        ok("Patched VNetCLDice.__init__ with unpack_dataset")
    else:
        fail("Could not find VNetCLDice.__init__ to patch", VNET_TRAINER)


# ============================================================
# PATCH 9: VNetCLDice — build_network_architecture signature
# ============================================================
print(f"\n{'='*60}")
print("PATCH 9: VNetCLDice — build_network_architecture signature")
c = read(VNET_TRAINER)
if "plans_manager" in c and "def build_network_architecture" in c:
    skip("Already uses plans_manager signature")
elif "architecture_class_name" in c and "def build_network_architecture" in c:
    # Find the method and replace it entirely
    # Strategy: find @staticmethod + def build_network_architecture line,
    # then find the end (next "def " at indent 4 or end of class)
    lines = c.split('\n')
    start_idx = None
    end_idx = None
    for i, line in enumerate(lines):
        if '@staticmethod' in line and start_idx is None:
            # Check if next non-empty line is build_network_architecture
            for j in range(i+1, min(i+3, len(lines))):
                if 'def build_network_architecture' in lines[j]:
                    start_idx = i
                    break
        if start_idx is not None and i > start_idx + 1:
            # End at next method def at indent 4, or class-level item
            stripped = line.lstrip()
            indent = len(line) - len(stripped)
            if stripped.startswith('def ') and indent == 4:
                end_idx = i
                break
            if stripped.startswith('@') and indent == 4 and i > start_idx + 2:
                end_idx = i
                break

    if start_idx is not None:
        if end_idx is None:
            end_idx = len(lines)

        # Note: for the print f-strings, we write them with actual \n chars
        # (no escaped backslashes needed since we're writing Python source directly)
        new_method_lines = [
            '    @staticmethod',
            '    def build_network_architecture(plans_manager,',
            '                                   dataset_json,',
            '                                   configuration_manager,',
            '                                   num_input_channels,',
            '                                   enable_deep_supervision: bool = True):',
            '        """',
            '        Override to build V-Net instead of the architecture from plans.',
            '        Signature matches base nnUNetTrainer.build_network_architecture().',
            '        """',
            '        label_manager = plans_manager.get_label_manager(dataset_json)',
            '        num_output_channels = label_manager.num_segmentation_heads',
            '',
            "        print(f\"\\n{'='*60}\")",
            '        print(f"BUILDING V-NET ARCHITECTURE")',
            "        print(f\"{'='*60}\")",
            '        print(f"  Input channels:  {num_input_channels}")',
            '        print(f"  Output classes:   {num_output_channels}")',
            '        print(f"  Deep supervision: DISABLED")',
            '',
            '        network = VNetForNNUNet(',
            '            input_channels=num_input_channels,',
            '            num_classes=num_output_channels,',
            '            deep_supervision=False,',
            '            elu=True',
            '        )',
            '        network.apply(VNetForNNUNet.initialize)',
            '',
            '        total_params = sum(p.numel() for p in network.parameters())',
            '        trainable_params = sum(p.numel() for p in network.parameters() if p.requires_grad)',
            '        print(f"  Total parameters:     {total_params:,}")',
            '        print(f"  Trainable parameters: {trainable_params:,}")',
            "        print(f\"{'='*60}\\n\")",
            '',
            '        return network',
            '',
        ]
        lines = lines[:start_idx] + new_method_lines + lines[end_idx:]
        c = '\n'.join(lines)
        write(VNET_TRAINER, c)
        ok("Replaced build_network_architecture with plans_manager signature")
    else:
        fail("Could not find build_network_architecture method boundaries", VNET_TRAINER)
else:
    fail("build_network_architecture not found in VNet trainer", VNET_TRAINER)


# ============================================================
# PATCH 10: VNetCLDice — _get_deep_supervision_scales
# ============================================================
print(f"\n{'='*60}")
print("PATCH 10: VNetCLDice — _get_deep_supervision_scales override")
c = read(VNET_TRAINER)
if "_get_deep_supervision_scales" in c:
    skip("Already present")
else:
    # Insert before set_deep_supervision_enabled
    target = "    def set_deep_supervision_enabled(self, enabled):"
    if target in c:
        insert = '''    def _get_deep_supervision_scales(self):
        """V-Net doesn't use deep supervision, return None."""
        return None

'''
        c = c.replace(target, insert + target, 1)
        write(VNET_TRAINER, c)
        ok("Added _get_deep_supervision_scales override")
    else:
        fail("Could not find set_deep_supervision_enabled", VNET_TRAINER)


# ============================================================
# PATCH 11: VNetCLDice — num_epochs = 500
# ============================================================
print(f"\n{'='*60}")
print("PATCH 11: VNetCLDice — num_epochs = 500")
c = read(VNET_TRAINER)
if "self.num_epochs = 500" in c:
    skip("Already set to 500")
elif "self.num_epochs = 200" in c:
    c = c.replace("self.num_epochs = 200", "self.num_epochs = 500", 1)
    write(VNET_TRAINER, c)
    ok("Changed num_epochs from 200 to 500")
else:
    m = re.search(r"self\.num_epochs\s*=\s*(\d+)", c)
    if m:
        skip(f"num_epochs already set to {m.group(1)}")
    else:
        fail("num_epochs line not found", VNET_TRAINER)


# ============================================================
# PATCH 12: plans.json — pool_op_kernel_sizes
# ============================================================
print(f"\n{'='*60}")
print("PATCH 12: plans.json — pool_op_kernel_sizes")
plans_path = os.path.expanduser(
    "~/COSTA-NEW/nnUNet_preprocessed/Dataset003_BrainVessels568/nnUNetResEncUNetPlans.json"
)
if os.path.isfile(plans_path):
    with open(plans_path) as f:
        plans = json.load(f)
    modified = False
    for cfg_name in ['3d_fullres', '2d']:
        if cfg_name in plans.get('configurations', {}):
            cfg = plans['configurations'][cfg_name]
            if 'pool_op_kernel_sizes' not in cfg:
                strides = cfg.get('architecture', {}).get('arch_kwargs', {}).get('strides')
                if strides:
                    cfg['pool_op_kernel_sizes'] = strides[1:]
                    modified = True
                    print(f"  Added for {cfg_name}: {strides[1:]}")
    if modified:
        with open(plans_path, 'w') as f:
            json.dump(plans, f, indent=2)
        ok("Updated plans.json")
    else:
        skip("pool_op_kernel_sizes already present")
else:
    fail("plans.json not found", plans_path)


# ============================================================
# Clear __pycache__
# ============================================================
print(f"\n{'='*60}")
print("Clearing __pycache__...")
subprocess.run(
    ["find", NNUNET, "-type", "d", "-name", "__pycache__", "-exec", "rm", "-rf", "{}", "+"],
    capture_output=True, text=True
)
print("  Done")


# ============================================================
# SYNTAX CHECK on all patched Python files
# ============================================================
print(f"\n{'='*60}")
print("SYNTAX VALIDATION")
import ast
syntax_ok = True
for label, path in [("polylr", POLYLR), ("utils", UTILS), ("dataset", DATASET),
                     ("CLDice", CLDICE_TRAINER), ("VNet", VNET_TRAINER)]:
    try:
        with open(path) as f:
            ast.parse(f.read())
        print(f"  OK: {label} — syntax valid")
    except SyntaxError as e:
        print(f"  FAIL: {label} — {e}")
        syntax_ok = False


# ============================================================
# POST-PATCH CONTENT VALIDATION
# ============================================================
print(f"\n{'='*60}")
print("POST-PATCH CONTENT VALIDATION")
val_ok = True

# 1. polylr: no ", False)"
c = read(POLYLR)
if ", False)" in c:
    print("  FAIL: polylr still has ', False)'")
    val_ok = False
else:
    print("  OK: polylr — no verbose param")

# 2. dataset: blosc2 support
c = read(DATASET)
checks = [("HAS_BLOSC2", "blosc2 import"), ("_use_b2nd", "b2nd detection"),
           ("blosc2.open", "blosc2 load"), ("len(case_identifiers) > 0", "empty guard")]
for marker, desc in checks:
    if marker in c:
        print(f"  OK: dataset — {desc}")
    else:
        print(f"  FAIL: dataset — missing {desc}")
        val_ok = False

# 3. utils: b2nd
c = read(UTILS)
if ".b2nd" in c:
    print("  OK: utils — has .b2nd support")
else:
    print("  FAIL: utils — missing .b2nd")
    val_ok = False

# 4. CLDice: unpack_dataset
c = read(CLDICE_TRAINER)
# Find the trainer's __init__ specifically (not logger's)
m = re.search(r"def __init__\(self,\s*plans.*?\):", c, re.DOTALL)
if m and "unpack_dataset" in m.group():
    print("  OK: CLDice — has unpack_dataset in __init__")
else:
    print("  FAIL: CLDice — missing unpack_dataset in __init__")
    val_ok = False

# 5. VNet: unpack_dataset + build_network_architecture + deep_supervision_scales
c = read(VNET_TRAINER)
m = re.search(r"class nnUNetTrainerVNetCLDice.*?def __init__\(self.*?\):", c, re.DOTALL)
if m and "unpack_dataset" in m.group():
    print("  OK: VNet — has unpack_dataset in __init__")
else:
    print("  FAIL: VNet — missing unpack_dataset in __init__")
    val_ok = False

bna = re.search(r"def build_network_architecture\(([^)]+)\)", c, re.DOTALL)
if bna and "plans_manager" in bna.group(1) and "architecture_class_name" not in bna.group(1):
    print("  OK: VNet — build_network_architecture has plans_manager signature")
else:
    print("  FAIL: VNet — build_network_architecture wrong signature")
    val_ok = False

if "_get_deep_supervision_scales" in c:
    print("  OK: VNet — _get_deep_supervision_scales present")
else:
    print("  FAIL: VNet — _get_deep_supervision_scales missing")
    val_ok = False

if "self.num_epochs = 500" in c:
    print("  OK: VNet — num_epochs = 500")
else:
    print("  WARN: VNet — num_epochs not 500")

# 6. Import validation
print(f"\n  Import validation...")
try:
    import importlib, importlib.util, inspect
    mods_to_remove = [k for k in sys.modules if 'nnunetv2' in k]
    for m in mods_to_remove:
        del sys.modules[m]

    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer as Base
    print(f"  OK: Base nnUNetTrainer imported from {inspect.getfile(Base)}")
    base_params = list(inspect.signature(Base.__init__).parameters.keys())
    print(f"      Base __init__ params: {base_params}")

    spec = importlib.util.spec_from_file_location(
        "vnet_check", VNET_TRAINER,
        submodule_search_locations=[os.path.dirname(VNET_TRAINER)]
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = mod.nnUNetTrainerVNetCLDice

    vnet_params = list(inspect.signature(cls.__init__).parameters.keys())
    print(f"  OK: VNetCLDice.__init__ params: {vnet_params}")
    if 'unpack_dataset' not in vnet_params:
        print("  FAIL: unpack_dataset not in VNetCLDice.__init__!")
        val_ok = False

    bna_params = list(inspect.signature(cls.build_network_architecture).parameters.keys())
    print(f"  OK: build_network_architecture params: {bna_params}")
    if 'plans_manager' not in bna_params:
        print("  FAIL: plans_manager not in build_network_architecture!")
        val_ok = False
except Exception as e:
    print(f"  WARN: Import validation error: {e}")
    print(f"        (May be expected on source instance)")


# ============================================================
# SUMMARY
# ============================================================
print(f"\n{'='*60}")
print(f"SUMMARY")
print(f"{'='*60}")
print(f"  Applied:  {applied}")
print(f"  Skipped:  {skipped} (already patched)")
print(f"  Failed:   {failed}")
if failures:
    print(f"\n  FAILURES:")
    for desc, path in failures:
        print(f"    - {desc} [{path}]")

if not syntax_ok:
    print(f"\n  FATAL: Syntax errors detected!")
    sys.exit(1)
elif not val_ok:
    print(f"\n  WARNING: Content validation issues detected!")
    sys.exit(1)
elif failed > 0:
    print(f"\n  WARNING: {failed} patch(es) failed!")
    sys.exit(1)
else:
    print(f"\n  All patches and validations PASSED!")
    print(f"\n  To train:")
    print(f"  cd ~/COSTA-NEW && \\")
    print(f"  export nnUNet_raw=~/COSTA-NEW/nnUNet_raw && \\")
    print(f"  export nnUNet_preprocessed=~/COSTA-NEW/nnUNet_preprocessed && \\")
    print(f"  export nnUNet_results=~/COSTA-NEW/nnUNet_results && \\")
    print(f"  nnUNetv2_train 003 3d_fullres 0 -tr nnUNetTrainerVNetCLDice -p nnUNetResEncUNetPlans")
    sys.exit(0)

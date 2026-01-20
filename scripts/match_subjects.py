"""
Subject Matching Script v3 (with comprehensive validation)
Finds IXI subjects that have T1, T2, AND COSTA vessel mask.
Includes:
- MRA file tracking for alignment verification
- Deterministic file selection (sorted)
- Full session verification (T1, T2, AND mask)
- Dual site verification (folder AND filename)
- Corrected statistics
- Path safety warnings
- Stricter ID parsing
"""

import os
import re
import pandas as pd
from pathlib import Path
from collections import defaultdict
import warnings

# === CONFIGURATION ===
BASE_DIR = Path("/home/ubuntu/COSTA")
T1_DIR = BASE_DIR / "IXI_Dataset" / "T1"
T2_DIR = BASE_DIR / "IXI_Dataset" / "T2"
# MRA images are in COSTA-Dataset-v1/imagesTr/ (same structure as masks)
MRA_DIRS = [
    BASE_DIR / "COSTA-Dataset-v1" / "imagesTr" / "IXI-Guys",
    BASE_DIR / "COSTA-Dataset-v1" / "imagesTr" / "IXI-HH",
    BASE_DIR / "COSTA-Dataset-v1" / "imagesTr" / "IXI-IOP",
]
COSTA_DIRS = [
    BASE_DIR / "COSTA-Dataset-v1" / "labelsTr" / "IXI-Guys",
    BASE_DIR / "COSTA-Dataset-v1" / "labelsTr" / "IXI-HH",
    BASE_DIR / "COSTA-Dataset-v1" / "labelsTr" / "IXI-IOP",
]
OUTPUT_CSV = BASE_DIR / "matched_subjects.csv"
REPORT_CSV = BASE_DIR / "matching_report.csv"


def extract_ixi_id(filename):
    """
    Extract IXI subject ID from filename using STRICT parsing.
    Expects ID at the START of the filename (after removing common prefixes).
    
    Valid examples:
        'IXI068-Guys-0756-T1.nii.gz' -> 'IXI068'
        'IXI068-Guys-0756-MRA_IXI-Guys.nii.gz' -> 'IXI068'
    
    Rejected examples (returns None):
        'registration_IXI001_to_IXI002.nii' -> None (ambiguous)
        'backup_IXI068.nii.gz' -> None (not at standard position)
    """
    # Strict pattern: ID must be at start, followed by hyphen and site
    match = re.match(r'^(IXI\d{3})-', filename)
    if match:
        return match.group(1)
    
    # If strict fails, log warning and return None (don't guess)
    if 'IXI' in filename:
        # There's an IXI pattern but not in expected position
        return None  # Explicitly reject ambiguous cases
    
    return None


def extract_site(filename):
    """
    Extract site from filename.
    
    Pattern: IXI###-SITE-####-...
    Valid sites: Guys, HH, IOP
    """
    match = re.match(r'^IXI\d{3}-(\w+)-', filename)
    if match:
        site = match.group(1)
        if site in ['Guys', 'HH', 'IOP']:
            return site
    return None


def extract_session(filename):
    """
    Extract session ID from filename.
    
    Pattern: IXI###-SITE-SESSION-...
    Example: 'IXI068-Guys-0756-T1.nii.gz' -> '0756'
    """
    match = re.match(r'^IXI\d{3}-\w+-(\d+)-', filename)
    return match.group(1) if match else None


def check_path_safety(path_str):
    """
    Check if path contains characters that might cause issues in shell scripts.
    Returns list of warnings.
    """
    warnings_list = []
    if ' ' in path_str:
        warnings_list.append(f"Path contains spaces: {path_str}")
    if any(c in path_str for c in ['$', '`', '!', '*', '?']):
        warnings_list.append(f"Path contains shell special characters: {path_str}")
    return warnings_list


def get_files_with_metadata(directory, modality_name, pattern="*.nii.gz"):
    """
    Get dictionary mapping IXI ID -> SORTED list of file metadata.
    Sorting ensures deterministic selection.
    
    Returns:
        dict: {ixi_id: [sorted list of file info dicts]}
        int: count of files found
        list: any issues detected
    """
    files = defaultdict(list)
    issues = []
    count = 0
    
    if not directory.exists():
        print(f"  WARNING: Directory not found: {directory}")
        return files, 0, issues
    
    # Get all files and SORT them for deterministic ordering
    all_files = sorted(directory.glob(pattern))
    
    for f in all_files:
        count += 1
        ixi_id = extract_ixi_id(f.name)
        
        if ixi_id is None:
            if 'IXI' in f.name:
                issues.append({
                    "subject_id": "UNKNOWN",
                    "issue": f"Ambiguous/malformed {modality_name} filename",
                    "details": f.name
                })
            continue
        
        site = extract_site(f.name)
        session = extract_session(f.name)
        
        # Check path safety
        path_warnings = check_path_safety(str(f))
        if path_warnings:
            for w in path_warnings:
                issues.append({
                    "subject_id": ixi_id,
                    "issue": f"Path safety warning ({modality_name})",
                    "details": w
                })
        
        files[ixi_id].append({
            "path": str(f),
            "site": site,
            "session": session,
            "filename": f.name
        })
    
    return files, count, issues


def main():
    print("=" * 70)
    print("Subject Matching Script v3 (comprehensive validation)")
    print("=" * 70)
    
    all_issues = []  # Collect all issues for reporting
    
    # === PATH SAFETY CHECK ===
    print(f"\n{'=' * 70}")
    print("PATH SAFETY CHECK")
    print(f"{'=' * 70}")
    
    if ' ' in str(T1_DIR):
        print(f"WARNING: T1 directory contains spaces: {T1_DIR}")
        print("   This may cause issues with bash scripts. Consider renaming.")
        all_issues.append({
            "subject_id": "GLOBAL",
            "issue": "Directory contains spaces",
            "details": str(T1_DIR)
        })
    else:
        print("✅ Directory paths are shell-safe")
    
    # === COLLECT T1 FILES ===
    print(f"\n{'=' * 70}")
    print("SCANNING T1 FILES")
    print(f"{'=' * 70}")
    print(f"Directory: {T1_DIR}")
    
    t1_files, t1_count, t1_issues = get_files_with_metadata(T1_DIR, "T1")
    all_issues.extend(t1_issues)
    print(f"  Total files found: {t1_count}")
    print(f"  Unique subject IDs: {len(t1_files)}")
    
    # Check for duplicates
    t1_duplicates = {k: v for k, v in t1_files.items() if len(v) > 1}
    if t1_duplicates:
        print(f"  WARNING: {len(t1_duplicates)} subjects have MULTIPLE T1 files:")
        for subj, files in sorted(t1_duplicates.items())[:5]:
            print(f"      {subj}: {[f['filename'] for f in files]}")
            print(f"        → Will use: {files[0]['filename']} (first alphabetically)")
            all_issues.append({
                "subject_id": subj,
                "issue": "Multiple T1 files (using first alphabetically)",
                "details": str([f['filename'] for f in files])
            })
        if len(t1_duplicates) > 5:
            print(f"      ... and {len(t1_duplicates) - 5} more")
    
    # === COLLECT T2 FILES ===
    print(f"\n{'=' * 70}")
    print("SCANNING T2 FILES")
    print(f"{'=' * 70}")
    print(f"Directory: {T2_DIR}")
    
    t2_files, t2_count, t2_issues = get_files_with_metadata(T2_DIR, "T2")
    all_issues.extend(t2_issues)
    print(f"  Total files found: {t2_count}")
    print(f"  Unique subject IDs: {len(t2_files)}")
    
    t2_duplicates = {k: v for k, v in t2_files.items() if len(v) > 1}
    if t2_duplicates:
        print(f"  WARNING: {len(t2_duplicates)} subjects have MULTIPLE T2 files:")
        for subj, files in sorted(t2_duplicates.items())[:5]:
            print(f"      {subj}: {[f['filename'] for f in files]}")
            print(f"        → Will use: {files[0]['filename']} (first alphabetically)")
            all_issues.append({
                "subject_id": subj,
                "issue": "Multiple T2 files (using first alphabetically)",
                "details": str([f['filename'] for f in files])
            })
    
    # === COLLECT MRA FILES (if available) ===
    print(f"\n{'=' * 70}")
    print("SCANNING MRA FILES (for alignment verification)")
    print(f"{'=' * 70}")
    
    mra_files = defaultdict(list)
    mra_total_count = 0
    mra_dirs_found = 0
    
    for mra_dir in MRA_DIRS:
        if mra_dir.exists():
            mra_dirs_found += 1
            mra_files_in_dir, mra_count, mra_issues = get_files_with_metadata(mra_dir, "MRA")
            all_issues.extend(mra_issues)
            mra_total_count += mra_count
            # Merge into main dict
            for subj_id, file_list in mra_files_in_dir.items():
                mra_files[subj_id].extend(file_list)
            print(f"  {mra_dir.name}: {mra_count} files")
        else:
            print(f"  WARNING: MRA directory not found: {mra_dir}")
    
    if mra_dirs_found > 0:
        print(f"  Total MRA files found: {mra_total_count}")
        print(f"  Unique MRA subject IDs: {len(mra_files)}")
    else:
        print(f"  ℹ️  No MRA directories found.")
        print("     MRA files are optional but useful for alignment verification.")
    
    # === COLLECT COSTA MASK FILES ===
    print(f"\n{'=' * 70}")
    print("SCANNING COSTA MASK FILES")
    print(f"{'=' * 70}")
    
    mask_files = defaultdict(list)
    folder_counts = {}  # Track counts per folder correctly
    
    for costa_dir in COSTA_DIRS:
        folder_site = costa_dir.name.replace("IXI-", "")
        folder_counts[costa_dir.name] = 0
        
        if not costa_dir.exists():
            print(f"  WARNING: Directory not found: {costa_dir}")
            continue
        
        # Get SORTED file list for deterministic ordering
        mask_files_in_dir = sorted(costa_dir.glob("*.nii.gz"))
        
        for f in mask_files_in_dir:
            folder_counts[costa_dir.name] += 1
            
            ixi_id = extract_ixi_id(f.name)
            if ixi_id is None:
                all_issues.append({
                    "subject_id": "UNKNOWN",
                    "issue": "Ambiguous mask filename",
                    "details": f.name
                })
                continue
            
            # Extract site from FILENAME (not just folder)
            filename_site = extract_site(f.name)
            
            # Also try to get site from the suffix pattern like "MRA_IXI-Guys"
            suffix_match = re.search(r'_IXI-(\w+)\.nii\.gz$', f.name)
            suffix_site = suffix_match.group(1) if suffix_match else None
            
            # Extract session from mask filename
            mask_session = extract_session(f.name)
            
            # Verify folder site matches filename indicators
            site_sources = {
                'folder': folder_site,
                'filename': filename_site,
                'suffix': suffix_site
            }
            unique_sites = set(v for v in site_sources.values() if v)
            
            if len(unique_sites) > 1:
                all_issues.append({
                    "subject_id": ixi_id,
                    "issue": "Mask site inconsistency (folder vs filename)",
                    "details": f"folder={folder_site}, filename={filename_site}, suffix={suffix_site}"
                })
            
            mask_files[ixi_id].append({
                "path": str(f),
                "folder_site": folder_site,
                "filename_site": filename_site,
                "suffix_site": suffix_site,
                "session": mask_session,
                "filename": f.name,
                "folder": costa_dir.name
            })
        
        print(f"  {costa_dir.name}: {folder_counts[costa_dir.name]} files")
    
    print(f"  Total unique mask subject IDs: {len(mask_files)}")
    
    # Check for mask duplicates
    mask_duplicates = {k: v for k, v in mask_files.items() if len(v) > 1}
    if mask_duplicates:
        print(f"  WARNING: {len(mask_duplicates)} subjects have MULTIPLE mask files:")
        for subj, files in sorted(mask_duplicates.items())[:5]:
            print(f"      {subj}: {[f['filename'] for f in files]}")
            all_issues.append({
                "subject_id": subj,
                "issue": "Multiple mask files",
                "details": str([f['filename'] for f in files])
            })
    
    # === FIND INTERSECTION ===
    t1_ids = set(t1_files.keys())
    t2_ids = set(t2_files.keys())
    mask_ids = set(mask_files.keys())
    mra_ids = set(mra_files.keys()) if mra_files else set()
    
    valid_ids = t1_ids & t2_ids & mask_ids
    
    # === PER-SUBJECT MISSING DATA REPORT ===
    print(f"\n{'=' * 70}")
    print("PER-SUBJECT MISSING DATA REPORT")
    print(f"{'=' * 70}")
    
    mask_no_t1 = sorted(mask_ids - t1_ids)
    if mask_no_t1:
        print(f"\n❌ {len(mask_no_t1)} COSTA subjects MISSING T1:")
        for subj in mask_no_t1:
            print(f"    {subj}")
            all_issues.append({"subject_id": subj, "issue": "Has mask but missing T1", "details": ""})
    
    mask_no_t2 = sorted(mask_ids - t2_ids)
    if mask_no_t2:
        print(f"\n❌ {len(mask_no_t2)} COSTA subjects MISSING T2:")
        for subj in mask_no_t2:
            print(f"    {subj}")
            all_issues.append({"subject_id": subj, "issue": "Has mask but missing T2", "details": ""})
    
    if mra_ids:
        mask_no_mra = sorted(mask_ids - mra_ids)
        if mask_no_mra:
            print(f"\nWARNING: {len(mask_no_mra)} COSTA subjects MISSING MRA (for alignment verification)")
    
    # === BUILD MATCHED RECORDS ===
    print(f"\n{'=' * 70}")
    print("BUILDING MATCHED RECORDS")
    print(f"{'=' * 70}")
    
    records = []
    site_mismatches = []
    session_mismatches = []
    
    for ixi_id in sorted(valid_ids):
        # DETERMINISTIC SELECTION: files are already sorted, take first
        t1_info = t1_files[ixi_id][0]
        t2_info = t2_files[ixi_id][0]
        mask_info = mask_files[ixi_id][0]
        mra_info = mra_files[ixi_id][0] if ixi_id in mra_files else None
        
        # --- SITE VERIFICATION ---
        t1_site = t1_info['site']
        t2_site = t2_info['site']
        mask_folder_site = mask_info['folder_site']
        mask_filename_site = mask_info['filename_site']
        
        # Check all sites match
        all_sites = [t1_site, t2_site, mask_folder_site]
        if mask_filename_site:
            all_sites.append(mask_filename_site)
        
        unique_sites = set(s for s in all_sites if s)
        sites_match = len(unique_sites) == 1
        
        if not sites_match:
            site_mismatches.append(ixi_id)
            all_issues.append({
                "subject_id": ixi_id,
                "issue": "Site mismatch across modalities",
                "details": f"T1={t1_site}, T2={t2_site}, Mask(folder)={mask_folder_site}, Mask(file)={mask_filename_site}"
            })
        
        # --- SESSION VERIFICATION (including mask!) ---
        t1_session = t1_info['session']
        t2_session = t2_info['session']
        mask_session = mask_info['session']
        
        sessions = {'T1': t1_session, 'T2': t2_session, 'Mask': mask_session}
        unique_sessions = set(s for s in sessions.values() if s)
        sessions_match = len(unique_sessions) == 1
        
        if not sessions_match:
            session_mismatches.append(ixi_id)
            all_issues.append({
                "subject_id": ixi_id,
                "issue": "Session mismatch (potential time-travel error)",
                "details": f"T1={t1_session}, T2={t2_session}, Mask={mask_session}"
            })
        
        # Build record
        record = {
            "subject_id": ixi_id,
            "site": t1_site,  # Use T1 site as canonical
            "t1_path": t1_info['path'],
            "t2_path": t2_info['path'],
            "mask_path": mask_info['path'],
            "mra_path": mra_info['path'] if mra_info else "",
            "t1_site": t1_site,
            "t2_site": t2_site,
            "mask_folder_site": mask_folder_site,
            "mask_filename_site": mask_filename_site,
            "t1_session": t1_session,
            "t2_session": t2_session,
            "mask_session": mask_session,
            "sites_match": sites_match,
            "sessions_match": sessions_match,
            "all_validated": sites_match and sessions_match,
        }
        records.append(record)
    
    df = pd.DataFrame(records)
    
    # === VERIFICATION SUMMARY ===
    print(f"\n{'=' * 70}")
    print("VERIFICATION SUMMARY")
    print(f"{'=' * 70}")
    
    print(f"\nSite Verification:")
    if site_mismatches:
        print(f"  ❌ {len(site_mismatches)} subjects have site mismatches:")
        for subj in site_mismatches[:10]:
            r = df[df['subject_id'] == subj].iloc[0]
            print(f"      {subj}: T1={r['t1_site']}, T2={r['t2_site']}, Mask={r['mask_folder_site']}")
        if len(site_mismatches) > 10:
            print(f"      ... and {len(site_mismatches) - 10} more")
    else:
        print("  ✅ All subjects have consistent sites")
    
    print(f"\nSession Verification (T1, T2, AND Mask):")
    if session_mismatches:
        print(f"  WARNING: {len(session_mismatches)} subjects have session mismatches:")
        for subj in session_mismatches[:10]:
            r = df[df['subject_id'] == subj].iloc[0]
            print(f"      {subj}: T1={r['t1_session']}, T2={r['t2_session']}, Mask={r['mask_session']}")
        if len(session_mismatches) > 10:
            print(f"      ... and {len(session_mismatches) - 10} more")
    else:
        print("  ✅ All subjects have consistent sessions across T1/T2/Mask")
    
    # === FINAL SUMMARY ===
    print(f"\n{'=' * 70}")
    print("FINAL SUMMARY")
    print(f"{'=' * 70}")
    
    fully_validated = len(df[df['all_validated']])
    
    print(f"\n  Dataset Counts:")
    print(f"    T1 files:                {len(t1_ids)}")
    print(f"    T2 files:                {len(t2_ids)}")
    print(f"    Mask files:              {len(mask_ids)}")
    print(f"    MRA files:               {len(mra_ids)} {'(for alignment verification)' if mra_ids else '(not available)'}")
    
    print(f"\n  Matching Results:")
    print(f"    Matched (T1+T2+Mask):    {len(valid_ids)}")
    print(f"    With site issues:        {len(site_mismatches)}")
    print(f"    With session issues:     {len(session_mismatches)}")
    print(f"    Fully validated:         {fully_validated}")
    
    print(f"\n  Site Breakdown (matched subjects):")
    for site in ['Guys', 'HH', 'IOP']:
        count = len(df[df['site'] == site])
        validated = len(df[(df['site'] == site) & (df['all_validated'])])
        print(f"    {site}: {count} total, {validated} validated")
    
    # === SAVE OUTPUTS ===
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Saved matched subjects to: {OUTPUT_CSV}")
    
    if all_issues:
        issues_df = pd.DataFrame(all_issues)
        issues_df.to_csv(REPORT_CSV, index=False)
        print(f"WARNING: Saved {len(all_issues)} issues to: {REPORT_CSV}")
    
    # === RECOMMENDATIONS ===
    print(f"\n{'=' * 70}")
    print("RECOMMENDATIONS")
    print(f"{'=' * 70}")
    
    if fully_validated < len(valid_ids):
        print(f"\nWARNING: {len(valid_ids) - fully_validated} subjects have validation issues.")
        print("   Options:")
        print("   1. Exclude them (use only 'all_validated' == True)")
        print("   2. Investigate manually and decide case-by-case")
        print("   3. Proceed with caution (if issues are minor)")
    
    if not mra_ids:
        print(f"\n[NOTE] MRA files not found. Consider downloading for alignment verification:")
        print("   https://brain-development.org/ixi-dataset/")
    
    if ' ' in str(T1_DIR):
        print(f"\n[NOTE] Directory 'IXI Dataset' contains spaces.")
        print("   Consider renaming to 'IXI_Dataset' to avoid shell script issues.")
    
    print(f"\n✅ Use subjects where 'all_validated' == True for safest results.")
    print(f"   Fully validated subjects: {fully_validated}")
    
    return df


if __name__ == "__main__":
    df = main()
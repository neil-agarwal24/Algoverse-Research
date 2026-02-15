#!/usr/bin/env python3
"""
Parallel Registration Script
============================
Wrapper around registration.py that processes multiple subjects in parallel.

Usage:
    python scripts/registration_parallel.py --workers 12
    python scripts/registration_parallel.py --workers 12 --csv new_subjects.csv
"""

import os
import sys
import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import pandas as pd
import time


def process_single_subject(args_tuple):
    """Process a single subject using registration.py"""
    subject_id, csv_path, output_dir, force = args_tuple
    
    cmd = [
        sys.executable,
        '/home/ubuntu/COSTA/scripts/registration.py',
        '--subject', subject_id,
        '--csv', csv_path,
        '--output', output_dir,
    ]
    if force:
        cmd.append('--force')
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=900  # 15 min timeout per subject (safety margin for thread contention)
        )
        success = result.returncode == 0
        return {
            'subject_id': subject_id,
            'success': success,
            'returncode': result.returncode,
            'stdout': result.stdout[-500:] if result.stdout else '',  # Last 500 chars
            'stderr': result.stderr[-500:] if result.stderr else '',
        }
    except subprocess.TimeoutExpired:
        return {
            'subject_id': subject_id,
            'success': False,
            'returncode': -1,
            'stdout': '',
            'stderr': 'TIMEOUT after 900 seconds',
        }
    except Exception as e:
        return {
            'subject_id': subject_id,
            'success': False,
            'returncode': -1,
            'stdout': '',
            'stderr': str(e),
        }


def main():
    parser = argparse.ArgumentParser(
        description='Parallel registration for brain vessel segmentation'
    )
    parser.add_argument(
        '--workers', '-w',
        type=int,
        default=12,
        help='Number of parallel workers (default: 12)'
    )
    parser.add_argument(
        '--csv',
        type=str,
        default='/home/ubuntu/COSTA/matched_subjects.csv',
        help='Path to matched_subjects.csv'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='/home/ubuntu/COSTA/registered',
        help='Output directory'
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force re-processing even if outputs exist'
    )
    parser.add_argument(
        '--skip-existing',
        action='store_true',
        default=True,
        help='Skip subjects that already have outputs (default: True)'
    )
    
    args = parser.parse_args()
    
    # Load subjects
    print(f"Loading subjects from {args.csv}")
    df = pd.read_csv(args.csv)
    
    # Filter to validated subjects
    if 'all_validated' in df.columns:
        df = df[df['all_validated'] == True]
    
    subjects = df['subject_id'].tolist()
    print(f"Found {len(subjects)} subjects to process")
    
    # Check for existing outputs if skip-existing
    if args.skip_existing and not args.force:
        pending_subjects = []
        for subj in subjects:
            output_dir = os.path.join(args.output, subj)
            qa_file = os.path.join(output_dir, 'QA', 'metrics.json')
            if not os.path.exists(qa_file):
                pending_subjects.append(subj)
        
        print(f"Skipping {len(subjects) - len(pending_subjects)} already processed subjects")
        subjects = pending_subjects
    
    if len(subjects) == 0:
        print("All subjects already processed!")
        return
    
    print(f"\nProcessing {len(subjects)} subjects with {args.workers} workers")
    print(f"Estimated time: {len(subjects) * 4 / args.workers / 60:.1f} hours")
    print("=" * 60)
    
    # Prepare arguments for parallel processing
    task_args = [
        (subj, args.csv, args.output, args.force)
        for subj in subjects
    ]
    
    # Process in parallel
    results = []
    successful = 0
    failed = 0
    
    start_time = time.time()
    
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_single_subject, arg): arg[0] for arg in task_args}
        
        with tqdm(total=len(futures), desc="Registering") as pbar:
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                
                if result['success']:
                    successful += 1
                else:
                    failed += 1
                    # Print error for failed subjects
                    tqdm.write(f"❌ {result['subject_id']}: {result['stderr'][:100]}")
                
                pbar.update(1)
                pbar.set_postfix({'OK': successful, 'FAIL': failed})
    
    elapsed = time.time() - start_time
    
    # Summary
    print("\n" + "=" * 60)
    print("PARALLEL REGISTRATION COMPLETE")
    print("=" * 60)
    print(f"Total time: {elapsed / 3600:.1f} hours ({elapsed / 60:.1f} minutes)")
    print(f"Average per subject: {elapsed / len(subjects):.1f} seconds")
    print(f"✅ Successful: {successful}/{len(subjects)}")
    print(f"❌ Failed: {failed}/{len(subjects)}")
    
    # Save results
    results_df = pd.DataFrame(results)
    results_path = os.path.join(args.output, 'parallel_registration_results.csv')
    results_df.to_csv(results_path, index=False)
    print(f"\nResults saved to: {results_path}")
    
    # List failed subjects
    if failed > 0:
        print(f"\nFailed subjects:")
        for r in results:
            if not r['success']:
                print(f"  - {r['subject_id']}: {r['stderr'][:80]}")


if __name__ == '__main__':
    main()

import sqlite3
import pandas as pd
import sys
import os

def extract_kernel_stats(sqlite_file, output_prefix):
    """Extract CUDA kernel statistics from nsys SQLite export."""
    
    conn = sqlite3.connect(sqlite_file)
    
    # 1. CUDA Kernel Summary (most important)
    kernel_query = """
    SELECT 
        COALESCE(strings.value, 'Unknown') as kernel_name,
        COUNT(*) as num_calls,
        SUM(end - start) as total_time_ns,
        AVG(end - start) as avg_time_ns,
        MIN(end - start) as min_time_ns,
        MAX(end - start) as max_time_ns
    FROM CUPTI_ACTIVITY_KIND_KERNEL as kernels
    LEFT JOIN StringIds as strings ON kernels.demangledName = strings.id
    GROUP BY kernel_name
    ORDER BY total_time_ns DESC
    """
    
    try:
        kernel_df = pd.read_sql_query(kernel_query, conn)
        kernel_df['total_time_ms'] = kernel_df['total_time_ns'] / 1e6
        kernel_df['avg_time_us'] = kernel_df['avg_time_ns'] / 1e3
        kernel_df['min_time_us'] = kernel_df['min_time_ns'] / 1e3
        kernel_df['max_time_us'] = kernel_df['max_time_ns'] / 1e3
        kernel_df = kernel_df[['kernel_name', 'num_calls', 'total_time_ms', 'avg_time_us', 'min_time_us', 'max_time_us']]
        kernel_df.to_csv(f'{output_prefix}_kernel_summary.csv', index=False)
        print(f"Saved: {output_prefix}_kernel_summary.csv")
    except Exception as e:
        print(f"Error extracting kernel stats: {e}")
    
    # 2. Memory Operations Summary
    memcpy_query = """
    SELECT 
        CASE copyKind
            WHEN 1 THEN 'HtoD'
            WHEN 2 THEN 'DtoH'
            WHEN 8 THEN 'DtoD'
            ELSE 'Other'
        END as copy_kind,
        COUNT(*) as num_calls,
        SUM(end - start) as total_time_ns,
        SUM(bytes) as total_bytes
    FROM CUPTI_ACTIVITY_KIND_MEMCPY
    GROUP BY copy_kind
    ORDER BY total_time_ns DESC
    """
    
    try:
        memcpy_df = pd.read_sql_query(memcpy_query, conn)
        memcpy_df['total_time_ms'] = memcpy_df['total_time_ns'] / 1e6
        memcpy_df['total_mb'] = memcpy_df['total_bytes'] / (1024 * 1024)
        memcpy_df = memcpy_df[['copy_kind', 'num_calls', 'total_time_ms', 'total_mb']]
        memcpy_df.to_csv(f'{output_prefix}_memcpy_summary.csv', index=False)
        print(f"Saved: {output_prefix}_memcpy_summary.csv")
    except Exception as e:
        print(f"Error extracting memcpy stats: {e}")
    
    # 3. NVTX Ranges (Forward/Backward timing)
    nvtx_query = """
    SELECT 
        COALESCE(strings.value, 'Unknown') as range_name,
        COUNT(*) as num_calls,
        SUM(end - start) as total_time_ns,
        AVG(end - start) as avg_time_ns
    FROM NVTX_EVENTS as nvtx
    LEFT JOIN StringIds as strings ON nvtx.text = strings.id
    WHERE nvtx.eventType = 59  -- Range push/pop
    GROUP BY range_name
    ORDER BY total_time_ns DESC
    """
    
    try:
        nvtx_df = pd.read_sql_query(nvtx_query, conn)
        nvtx_df['total_time_ms'] = nvtx_df['total_time_ns'] / 1e6
        nvtx_df['avg_time_ms'] = nvtx_df['avg_time_ns'] / 1e6
        nvtx_df = nvtx_df[['range_name', 'num_calls', 'total_time_ms', 'avg_time_ms']]
        nvtx_df.to_csv(f'{output_prefix}_nvtx_summary.csv', index=False)
        print(f"Saved: {output_prefix}_nvtx_summary.csv")
    except Exception as e:
        print(f"Error extracting NVTX stats: {e}")
    
    # 4. Overall GPU utilization summary
    summary_query = """
    SELECT 
        'Total Kernel Time' as metric,
        SUM(end - start) / 1e6 as value_ms
    FROM CUPTI_ACTIVITY_KIND_KERNEL
    UNION ALL
    SELECT 
        'Total Memcpy Time' as metric,
        SUM(end - start) / 1e6 as value_ms
    FROM CUPTI_ACTIVITY_KIND_MEMCPY
    UNION ALL
    SELECT 
        'Kernel Launch Count' as metric,
        COUNT(*) as value_ms
    FROM CUPTI_ACTIVITY_KIND_KERNEL
    """
    
    try:
        summary_df = pd.read_sql_query(summary_query, conn)
        summary_df.to_csv(f'{output_prefix}_overall_summary.csv', index=False)
        print(f"Saved: {output_prefix}_overall_summary.csv")
    except Exception as e:
        print(f"Error extracting overall summary: {e}")
    
    conn.close()
    print(f"\nExtraction complete for {sqlite_file}")


def compare_profiles(custom_prefix, pyg_prefix):
    """Create a comparison CSV between custom and PyG kernels."""
    
    # Load kernel summaries
    custom_kernels = pd.read_csv(f'{custom_prefix}_kernel_summary.csv')
    pyg_kernels = pd.read_csv(f'{pyg_prefix}_kernel_summary.csv')
    
    # Add source column
    custom_kernels['source'] = 'Custom'
    pyg_kernels['source'] = 'PyG'
    
    # Combine and save
    combined = pd.concat([custom_kernels, pyg_kernels], ignore_index=True)
    combined.to_csv('kernel_comparison.csv', index=False)
    print("Saved: kernel_comparison.csv")
    
    # Create summary comparison
    custom_summary = pd.read_csv(f'{custom_prefix}_overall_summary.csv')
    pyg_summary = pd.read_csv(f'{pyg_prefix}_overall_summary.csv')
    
    custom_summary['source'] = 'Custom'
    pyg_summary['source'] = 'PyG'
    
    comparison = pd.concat([custom_summary, pyg_summary], ignore_index=True)
    comparison_pivot = comparison.pivot(index='metric', columns='source', values='value_ms')
    comparison_pivot['speedup'] = comparison_pivot['PyG'] / comparison_pivot['Custom']
    comparison_pivot.to_csv('overall_comparison.csv')
    print("Saved: overall_comparison.csv")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Extract single profile: python nsys_to_csv.py <sqlite_file> <output_prefix>")
        print("  Compare two profiles:   python nsys_to_csv.py --compare <custom_prefix> <pyg_prefix>")
        sys.exit(1)
    
    if sys.argv[1] == '--compare':
        if len(sys.argv) != 4:
            print("Usage: python nsys_to_csv.py --compare <custom_prefix> <pyg_prefix>")
            sys.exit(1)
        compare_profiles(sys.argv[2], sys.argv[3])
    else:
        if len(sys.argv) != 3:
            print("Usage: python nsys_to_csv.py <sqlite_file> <output_prefix>")
            sys.exit(1)
        extract_kernel_stats(sys.argv[1], sys.argv[2])
"""
Compare our results with the BioDeepHash paper (2024).
Generates comparison table and summary.
"""

import json
import os
from typing import Dict
try:
    import pandas as pd
except ImportError:
    pd = None  # pandas is optional, only used for DataFrame creation


# Paper results (from BioDeepHash 2024 paper)
PAPER_RESULTS = {
    "GAR_at_FAR_0.01": 0.96,  # 96.0%
    "EER": 0.025,  # 2.5%
    "GAR_at_FAR_0.001": 0.92,  # 92.0% (estimated)
    "hash_bits": 256
}


def load_our_results(results_file: str = "results/metrics.json") -> Dict:
    """
    Load our experimental results.
    
    Args:
        results_file: Path to metrics JSON file
        
    Returns:
        Dictionary with our results
    """
    if not os.path.exists(results_file):
        raise FileNotFoundError(f"Results file not found: {results_file}")
    
    with open(results_file, 'r') as f:
        return json.load(f)


def create_comparison_table(
    our_results: Dict,
    paper_results: Dict = None,
    save_path: str = "results/comparison_table.md"
) -> str:
    """
    Create comparison table in Markdown format.
    
    Args:
        our_results: Our experimental results
        paper_results: Paper results (default: PAPER_RESULTS)
        save_path: Path to save table
        
    Returns:
        Markdown table string
    """
    if paper_results is None:
        paper_results = PAPER_RESULTS
    
    # Extract metrics
    metrics_data = [
        {
            "Metric": "GAR@FAR=0.01",
            "Paper Result": f"{paper_results.get('GAR_at_FAR_0.01', 0)*100:.1f}%",
            "Our Result": f"{our_results.get('GAR_at_FAR_0.01', 0)*100:.2f}%",
            "Difference": f"{(our_results.get('GAR_at_FAR_0.01', 0) - paper_results.get('GAR_at_FAR_0.01', 0))*100:+.2f}%"
        },
        {
            "Metric": "GAR@FAR=0.001",
            "Paper Result": f"{paper_results.get('GAR_at_FAR_0.001', 0)*100:.1f}%",
            "Our Result": f"{our_results.get('GAR_at_FAR_0.001', 0)*100:.2f}%",
            "Difference": f"{(our_results.get('GAR_at_FAR_0.001', 0) - paper_results.get('GAR_at_FAR_0.001', 0))*100:+.2f}%"
        },
        {
            "Metric": "EER",
            "Paper Result": f"{paper_results.get('EER', 0)*100:.2f}%",
            "Our Result": f"{our_results.get('EER', 0)*100:.2f}%",
            "Difference": f"{(our_results.get('EER', 0) - paper_results.get('EER', 0))*100:+.2f}%"
        },
        {
            "Metric": "Hash Bits",
            "Paper Result": f"{paper_results.get('hash_bits', 256)}",
            "Our Result": f"{our_results.get('hash_bits', 256)}",
            "Difference": "-"
        }
    ]
    
    # Generate Markdown table
    markdown_table = "## Comparison with BioDeepHash Paper (2024)\n\n"
    markdown_table += "| Metric | Paper Result | Our Result | Difference |\n"
    markdown_table += "|--------|--------------|------------|------------|\n"
    
    for row in metrics_data:
        markdown_table += f"| {row['Metric']} | {row['Paper Result']} | {row['Our Result']} | {row['Difference']} |\n"
    
    # Save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(markdown_table)
    
    print(f"Comparison table saved to {save_path}")
    
    return markdown_table


def generate_comparison_summary(
    our_results: Dict,
    paper_results: Dict = None,
    save_path: str = "results/comparison_summary.md"
) -> str:
    """
    Generate detailed comparison summary.
    
    Args:
        our_results: Our experimental results
        paper_results: Paper results
        save_path: Path to save summary
        
    Returns:
        Summary text
    """
    if paper_results is None:
        paper_results = PAPER_RESULTS
    
    summary = "# Results Comparison: Our Implementation vs. BioDeepHash Paper\n\n"
    summary += "## Overview\n\n"
    summary += "This document compares our Deep Feature Hashing (DFH) implementation "
    summary += "with the results reported in the 2024 BioDeepHash paper.\n\n"
    
    summary += "## Key Metrics\n\n"
    
    # GAR@FAR=0.01
    our_gar_001 = our_results.get('GAR_at_FAR_0.01', 0)
    paper_gar_001 = paper_results.get('GAR_at_FAR_0.01', 0)
    diff_gar_001 = (our_gar_001 - paper_gar_001) * 100
    
    summary += f"### GAR@FAR=0.01\n"
    summary += f"- **Paper**: {paper_gar_001*100:.1f}%\n"
    summary += f"- **Our Result**: {our_gar_001*100:.2f}%\n"
    summary += f"- **Difference**: {diff_gar_001:+.2f}%\n\n"
    
    # EER
    our_eer = our_results.get('EER', 0)
    paper_eer = paper_results.get('EER', 0)
    diff_eer = (our_eer - paper_eer) * 100
    
    summary += f"### Equal Error Rate (EER)\n"
    summary += f"- **Paper**: {paper_eer*100:.2f}%\n"
    summary += f"- **Our Result**: {our_eer*100:.2f}%\n"
    summary += f"- **Difference**: {diff_eer:+.2f}%\n\n"
    
    # Analysis
    summary += "## Analysis\n\n"
    
    if abs(diff_gar_001) < 5:
        summary += "✅ Our GAR@FAR=0.01 is **close** to the paper's result.\n\n"
    elif diff_gar_001 > 0:
        summary += "⚠️ Our GAR@FAR=0.01 is **higher** than the paper's result. "
        summary += "This may be due to different dataset splits or hyperparameters.\n\n"
    else:
        summary += "⚠️ Our GAR@FAR=0.01 is **lower** than the paper's result. "
        summary += "Possible reasons: different architecture, training procedure, or dataset.\n\n"
    
    if abs(diff_eer) < 1:
        summary += "✅ Our EER is **close** to the paper's result.\n\n"
    elif diff_eer < 0:
        summary += "✅ Our EER is **lower** than the paper's result (better performance).\n\n"
    else:
        summary += "⚠️ Our EER is **higher** than the paper's result. "
        summary += "Consider tuning hyperparameters or training longer.\n\n"
    
    summary += "## Notes\n\n"
    summary += "- Results may vary due to different random seeds, dataset splits, or implementation details.\n"
    summary += "- The paper may have used additional techniques (data augmentation, ensemble methods, etc.).\n"
    summary += "- Our implementation focuses on a clean, reproducible baseline.\n\n"
    
    # Save
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print(f"Comparison summary saved to {save_path}")
    
    return summary


if __name__ == "__main__":
    # Load our results
    try:
        our_results = load_our_results()
        print("Creating comparison table...")
        create_comparison_table(our_results)
        print("Generating comparison summary...")
        generate_comparison_summary(our_results)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run evaluation first to generate metrics.json")


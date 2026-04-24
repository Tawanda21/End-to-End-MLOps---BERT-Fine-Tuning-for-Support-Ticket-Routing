"""Generate sample ticket data for training and testing."""

from pathlib import Path

import pandas as pd

from src.common.paths import get_data_dir


SAMPLE_TICKETS = [
    # Billing issues
    ("Invoice charged twice this month", "billing"),
    ("Need refund for duplicate payment", "billing"),
    ("Cannot update card details for renewal", "billing"),
    ("Subscription renewal failed", "billing"),
    ("Credit applied but invoice not updated", "billing"),
    
    # Account issues  
    ("Cannot reset my account password", "account"),
    ("Unable to verify MFA code", "account"),
    ("Team workspace invite link expired", "account"),
    ("Need to transfer ownership to another user", "account"),
    ("Can't remove member from team", "account"),
    
    # Technical issues
    ("Mobile app crashes at login", "technical"),
    ("Export to CSV fails with error code 502", "technical"),
    ("Dashboard takes forever to load", "technical"),
    ("API returns 500 error intermittently", "technical"),
    ("Real-time sync stopped working", "technical"),
]


def generate_sample_data(output_path: Path | None = None) -> Path:
    """
    Generate sample ticket data and save to CSV.
    
    Args:
        output_path: Path to save CSV. Defaults to data/tickets.csv
        
    Returns:
        Path to the generated CSV file
    """
    if output_path is None:
        output_path = get_data_dir() / "tickets.csv"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df = pd.DataFrame(SAMPLE_TICKETS, columns=["text", "label"])
    df.to_csv(output_path, index=False)
    
    print(f"✓ Sample data generated: {output_path}")
    print(f"  - Total samples: {len(df)}")
    print(f"  - Classes: {df['label'].unique().tolist()}")
    print(f"  - Samples per class:\n{df['label'].value_counts().to_string()}")
    
    return output_path


if __name__ == "__main__":
    generate_sample_data()

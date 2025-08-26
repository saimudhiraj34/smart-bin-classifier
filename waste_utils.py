# waste_utils.py
from labels import garbage_labels

def get_label_status(label):
    """
    Returns whether the given label is degradable, non-degradable, or not garbage.
    """
    return garbage_labels.get(label, "Unknown")

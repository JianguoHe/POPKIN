"""Source selection on labelled stellar and binary evolution tracks."""

import numpy as np


def search_star(
        data: np.ndarray,
        condition: str | None = None,
        required_events: list[str] | None = None
) -> np.ndarray:
    """
    Filter star data and return a boolean mask

    Parameters:
    -----------
    data : np.ndarray
        Star data
    condition : str | None
        Numerical filter condition, must return boolean values

        Supported operations:
        1. Comparison: <, >, <=, >=, ==, !=
        2. Logical: &, |, ~
        3. Direct boolean column: 'bound' or '~bound'

        Examples:
          - Comparison: "type == 'MS'"
          - Range: "(mass >= 5) & (mass <= 8)"
          - Boolean column: "bound" / "~bound"
          - Combination: "bound & (ecc >= 0.1)"
    required_events : List[str] | None
        Required event list, succeeds if any event exists in the data

    Returns:
    --------
    np.ndarray
        Boolean mask array, length equals len(data)
    """
    # Check if any required event exists
    if required_events and 'event' in data.dtype.names:
        if not np.any(np.isin(data['event'], required_events)):
            return np.zeros(len(data), dtype=bool)

    # Execute numerical filter
    if condition:
        namespace = {name: data[name] for name in data.dtype.names}
        mask = eval(condition, namespace)
        # Validate that condition returns boolean values
        if mask.dtype != bool:
            raise ValueError(
                f"condition must return boolean values, but got {mask.dtype}\n"
                f"  Your input: {condition}\n"
                f"  Hint: Please use comparison operators (<, >, <=, >=, ==, !=, &, |, ~)\n"
            )
    else:
        mask = np.ones(len(data), dtype=bool)

    return mask


def search_popsin_source(
        star_data: np.ndarray,
        target: dict,
) -> np.ndarray:
    """
    Search single population synthesis targets with filtering.

    Parameters:
    -----------
    star_data : np.ndarray
        Star dataset
    target : dict
                Configuration dictionary for the target source

    Returns:
    --------
    np.ndarray
        Boolean mask for the stars that satisfy the condition.
        Length equals len(star_data).
    """
    # Get filter condition
    star_condition = target.get('star')

    # Get event requirements
    star_events = target.get('events')

    # Search star
    mask = search_star(star_data, star_condition, star_events)

    return mask


def search_popbin_source(
        star1_data: np.ndarray,
        star2_data: np.ndarray,
        binary_data: np.ndarray,
        target: dict,
) -> np.ndarray:
    """
    Search binary population synthesis targets with automatic role matching.

    Parameters:
    -----------
    star1_data : np.ndarray
        Primary star dataset
    star2_data : np.ndarray
        Secondary star dataset
    binary_data : np.ndarray
        Binary system dataset
    target : dict
        Configuration dictionary for the target source

    Returns:
    --------
    np.ndarray
        Boolean mask for the binary systems that satisfy either combination.
        Length equals len(binary_data).
    """
    # Get filter conditions
    star1_condition = target.get('star1')
    star2_condition = target.get('star2')
    binary_condition = target.get('binary')

    # Get event requirements
    events = target.get('events')
    star1_events = events.get('star1') if events else None
    star2_events = events.get('star2') if events else None
    binary_events = events.get('binary') if events else None

    # Search star1/star2
    # Combination 1: star1_data uses star1 condition, star2_data uses star2 condition
    mask_star1_1 = search_star(star1_data, star1_condition, star1_events)
    mask_star2_2 = search_star(star2_data, star2_condition, star2_events)
    # Combination 2: star1_data uses star2 condition, star2_data uses star1 condition
    mask_star1_2 = search_star(star1_data, star2_condition, star2_events)
    mask_star2_1 = search_star(star2_data, star1_condition, star1_events)

    # Search binary systems
    mask_binary = search_star(binary_data, binary_condition, binary_events)

    # Combine masks for both combinations
    mask_1 = mask_star1_1 & mask_star2_2
    mask_2 = mask_star1_2 & mask_star2_1
    mask = (mask_1 | mask_2) & mask_binary

    return mask

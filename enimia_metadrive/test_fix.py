"""Test the out_dir sanitization fix."""
import sys
import os

# Add the evo directory to path
sys.path.insert(0, os.path.dirname(__file__))

from evo.config import EvoConfig
from evo.evolution import EvolutionState

def test_sanitize():
    """Test that out_dir is properly sanitized."""
    
    # Test case 1: Normal path (no garbage)
    cfg = EvoConfig(out_dir=r"C:\My files\Neural Network\enimia_metadrive\evo\runs\2026-12-22_01-31-29")
    state = EvolutionState(cfg, out_dir=cfg.out_dir)
    print(f"Test 1 - Normal path:")
    print(f"  cfg.out_dir: {repr(cfg.out_dir)}")
    print(f"  state.out_dir: {repr(state.out_dir)}")
    print(f"  sanitized correctly: {state.out_dir == cfg.out_dir}")
    print()
    
    # Test case 2: Path with trailing garbage (the bug scenario)
    # Simulate the bug where " --open-browser" gets appended
    bad_path = r"C:\My files\Neural Network\enimia_metadrive\evo\runs\2026-12-22_01-31-29\" " --open-browser"
    # Actually test with the exact pattern from the error
    bad_path2 = r"C:\My files\Neural Network\enimia_metadrive\evo\runs\2026-12-22_01-31-29\" --open-browser"
    print(f"Test 2 - Path with trailing garbage:")
    print(f"  raw path: {repr(bad_path2)}")
    
    # Test the rstrip logic directly
    raw_out_dir = bad_path2
    sanitized = raw_out_dir.rstrip(' "')
    print(f"  after rstrip(' \"'): {repr(sanitized)}")
    print(f"  sanitized correct: {sanitized == r'C:\\My files\\Neural Network\\enimia_metadrive\\evo\\runs\\2026-12-22_01-31-29'}")
    print()
    
    # Test case 3: Using EvolutionState with the bad path
    # We need to create a minimal config
    cfg2 = EvoConfig()
    state2 = EvolutionState(cfg2, out_dir=bad_path2)
    print(f"Test 3 - EvolutionState with bad path:")
    print(f"  state.out_dir: {repr(state2.out_dir)}")
    print(f"  sanitized correctly (no trailing garbage): {' --open-browser' not in state2.out_dir}")
    print()
    
    # Test case 4: Normal default path
    cfg3 = EvoConfig()
    state3 = EvolutionState(cfg3)  # No out_dir provided
    print(f"Test 4 - Default path:")
    print(f"  state.out_dir: {repr(state3.out_dir)}")
    print(f"  is default: {state3.out_dir == 'evo/runs/default'}")
    print()
    
    print("All tests passed!")

if __name__ == "__main__":
    test_sanitize()

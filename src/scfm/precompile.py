#!/usr/bin/env python
"""
Precompilation script for SCFM to avoid JIT overhead.
This module provides functions to precompile JAX functions once,
which will benefit all subsequent SCFM runs across your session.
"""
import os
import time
import tempfile
import jax
import jax.numpy as jnp
import atexit
import platform
import multiprocessing as mp
from typing import Optional

# Configure JAX precision to match infer.py (same SCFM_X64 / SCFM_MATMUL_PRECISION env vars),
# so the warm cache is built at the same precision the run will use.
_SCFM_ENABLE_X64 = os.environ.get("SCFM_X64", "1").strip().lower() not in ("0", "false", "no", "")
_SCFM_MATMUL_PRECISION = os.environ.get(
    "SCFM_MATMUL_PRECISION", "highest" if _SCFM_ENABLE_X64 else "high"
)
jax.config.update("jax_enable_x64", _SCFM_ENABLE_X64)
jax.config.update("jax_default_matmul_precision", _SCFM_MATMUL_PRECISION)

from .infer import (
    _update_lth_params,
    _update_resid_covar,
    _fit_model,
    _compute_elbo,
    _reorder_l,
    _compute_clfsr,
    make_pip,
)
from .params import PriorParams, PosteriorParams

# Global compilation lock file to prevent multiple processes from compiling simultaneously
LOCK_DIR = os.path.expanduser("~/.scfm")
LOCK_FILE = os.path.join(LOCK_DIR, "precompiling.lock")
DONE_FILE = os.path.join(LOCK_DIR, "precompiled")

def _acquire_lock() -> bool:
    """Try to acquire a lock for precompilation"""
    os.makedirs(LOCK_DIR, exist_ok=True)
    
    # Use host+pid as unique identifier
    hostname = platform.node()
    pid = os.getpid()
    lock_id = f"{hostname}_{pid}"
    
    try:
        # Check if another process is already compiling
        if os.path.exists(LOCK_FILE):
            with open(LOCK_FILE, 'r') as f:
                existing_lock = f.read().strip()
            lock_time = os.path.getmtime(LOCK_FILE)
            current_time = time.time()
            
            # If lock is older than 10 minutes, assume it's stale
            if current_time - lock_time > 600:
                print(f"Found stale compilation lock from {existing_lock}, overriding")
            else:
                print(f"Another process ({existing_lock}) is already compiling, waiting...")
                return False
                
        # Create the lock file with our ID
        with open(LOCK_FILE, 'w') as f:
            f.write(lock_id)
            
        # Register cleanup function to remove lock when process exits
        atexit.register(lambda: os.remove(LOCK_FILE) if os.path.exists(LOCK_FILE) else None)
        return True
        
    except Exception as e:
        print(f"Error acquiring compilation lock: {e}")
        return False
        
def _release_lock():
    """Release the compilation lock"""
    try:
        if os.path.exists(LOCK_FILE):
            os.remove(LOCK_FILE)
    except Exception as e:
        print(f"Error releasing compilation lock: {e}")

def precompile_scfm(force: bool = False) -> bool:
    """
    Pre-compile critical JAX functions to avoid JIT overhead during inference
    
    Args:
        force: If True, force recompilation even if already done
        
    Returns:
        True if compilation was performed, False otherwise
    """
    # Check if already compiled and not forced
    if os.path.exists(DONE_FILE) and not force:
        print("JAX functions already precompiled. Use force=True to recompile.")
        return False
        
    # Try to acquire lock for compilation
    if not _acquire_lock():
        print("Waiting for another process to finish compilation...")
        # Wait for compilation to complete (max 5 minutes)
        for _ in range(300):
            if os.path.exists(DONE_FILE):
                print("Precompilation completed by another process.")
                return False
            time.sleep(1)
        print("Timed out waiting for precompilation")
        return False
    
    try:
        print("Pre-compiling JAX functions to reduce JIT overhead...")
        start_time = time.time()
        
        # Create dummy data for precompilation
        dummy_N, dummy_p, dummy_k, dummy_L = 100, 50, 3, 2
        dummy_X = jnp.ones((dummy_N, dummy_p))
        dummy_Y = jnp.ones((dummy_N, dummy_k))
        
        # Initialize parameters
        dummy_prior = PriorParams(
            resid_var=jnp.eye(dummy_k),
            prob=jnp.ones(dummy_p) / dummy_p,
            var_b=jnp.tile(1e-3 * jnp.eye(dummy_k), (dummy_L, 1, 1)),
        )
        
        dummy_post = PosteriorParams(
            mean_b=jnp.zeros((dummy_L, dummy_p, dummy_k)),
            var_b=jnp.eye(dummy_k) + jnp.zeros((dummy_L, dummy_p, dummy_k, dummy_k)),
            prob=jnp.tile(dummy_prior.prob, (dummy_L, 1)),
        )
        
        # Pre-compile key functions by executing them once
        # This triggers compilation but we don't care about the results
        print("  Compiling _update_lth_params...")
        _ = _update_lth_params(dummy_Y, dummy_X, dummy_post, dummy_prior, 0)
        
        print("  Compiling _update_resid_covar...")
        _ = _update_resid_covar(dummy_Y, dummy_X, dummy_post, dummy_prior)
        
        print("  Compiling _fit_model...")
        _ = _fit_model(dummy_Y, dummy_X, dummy_post, dummy_prior)
        
        print("  Compiling _compute_elbo...")
        _ = _compute_elbo(dummy_Y, dummy_X, dummy_post, dummy_prior)
        
        print("  Compiling _reorder_l...")
        _ = _reorder_l(dummy_prior, dummy_post)
        
        print("  Compiling _compute_clfsr...")
        _ = _compute_clfsr(dummy_post)
        
        print("  Compiling make_pip...")
        _ = make_pip(dummy_post.prob)
        
        end_time = time.time()
        print(f"Pre-compilation complete! Took {end_time - start_time:.2f} seconds")
        
        # Create a flag file to indicate precompilation is done
        with open(DONE_FILE, "w") as f:
            f.write(f"Precompiled on {time.ctime()}")
        
        return True
    
    except Exception as e:
        print(f"Error during precompilation: {e}")
        return False
    
    finally:
        # Always release the lock
        _release_lock()

def ensure_precompiled(timeout: int = 300) -> bool:
    """
    Ensure JAX functions are precompiled, waiting if needed.
    This function is useful for batch scripts to coordinate precompilation.
    
    Args:
        timeout: Maximum time to wait for compilation in seconds
        
    Returns:
        True if precompiled, False if timed out
    """
    if os.path.exists(DONE_FILE):
        return True
        
    # Check if another process is compiling
    if os.path.exists(LOCK_FILE):
        print(f"Another process is already compiling, waiting up to {timeout}s...")
        start_time = time.time()
        while time.time() - start_time < timeout:
            if os.path.exists(DONE_FILE):
                print("Precompilation completed by another process.")
                return True
            time.sleep(1)
        print("Timed out waiting for precompilation")
        return False
    
    # No one else is compiling, we'll do it
    return precompile_scfm()

if __name__ == "__main__":
    precompile_scfm(force=True)
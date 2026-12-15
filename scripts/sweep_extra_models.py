"""Run agreement_sweep.py with Qwen2.5-7B-Instruct allowed (E5 stage A and E6).

agreement_sweep.py is left unchanged so the source hashes recorded in the E3/E4 plan files stay valid; this wrapper
only adds batch sizes for the larger model and then calls its main(). Same commands and flags as agreement_sweep.py.
"""
import agreement_sweep as sweep

sweep.BATCHES = {**sweep.BATCHES, 'Qwen2.5-7B-Instruct': (96, 16)}

if __name__ == '__main__':
    sweep.main()

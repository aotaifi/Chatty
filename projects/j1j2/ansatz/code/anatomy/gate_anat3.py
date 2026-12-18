import os; d = '/scratch/a/A.Otaifi/wsloop_8x8_data/anatomy'; ok = all(os.path.exists(f'{d}/null_modes_{s}x{s}.json') for s in (6, 8)); print('GATE', 'PASS' if ok else 'FAIL')

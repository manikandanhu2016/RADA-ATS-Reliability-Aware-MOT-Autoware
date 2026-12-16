#!/usr/bin/env python3
# =============================================================================
# File        : ats_effective_survival.py
# Description : Effective ATS survival time of a track that was matched N_m
#               times with no misses and then coasts at 10 Hz. The track is
#               deleted at the first prune time t = 0.1 k where
#               1 + 2 N_m / (N_m + k + 1) < t (k = misses so far).
# Usage       : python3 tools/ats_effective_survival.py
# =============================================================================
print("N_m  survival_s  R_at_start")
for nm in [1,2,3,5,10,20,50,100,300,1000]:
    k=1
    while True:
        t=0.1*k
        if 1+2*nm/(nm+k+1) < t: break
        k+=1
    print(nm, round(t,1), "R_start=%.3f"%(nm/(nm+1)))

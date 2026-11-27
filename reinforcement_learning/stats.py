#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
df = pd.read_csv("results/random_metrics.csv")

print(df.head())

for i in range(1,6):
    print(f"De {(i-1)*50} à {i*50}")
    print("kill_count")
    print(df[(i-1)*50:i*50]["kill_count"].mean())
    print("total_reward")
    print(df[(i-1)*50:i*50]["total_reward"].mean())
    print("episode_tics")
    print(df[(i-1)*50:i*50]["episode_tics"].mean())

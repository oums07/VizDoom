#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pandas as pd
file=input("Quel fichier dans results")
df = pd.read_csv("results/"+file)


df["shots_fired"] = (
    (106 * df["kill_count"]
     - df["episode_tics"]
     - df["total_reward"]) / 5
).round().astype(int) #quand il est pas direct en csv

print(df.head())

for i in range(1,6):
    print(f"De {(i-1)*50} à {i*50}")
    print("kill_count")
    print(df[(i-1)*50:i*50]["kill_count"].mean())
    print("total_reward")
    print(df[(i-1)*50:i*50]["total_reward"].mean())
    print("episode_tics")
    print(df[(i-1)*50:i*50]["episode_tics"].mean())

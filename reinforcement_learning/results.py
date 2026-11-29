# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

output = os.popen("fd 'dqn.*summary|random.*summary'").read()
liste_sommaires = output.split()


def reinit_listes():
    global l_succes 
    global l_mean_reward
    global l_mean_shots
    global l_mean_tics
    l_succes = []
    l_mean_reward = []
    l_mean_shots = []
    l_mean_tics = []

def exploiter_listes(modèle):
    données_modèles[modèle] = {
       "m_succes" : round(sum(l_succes)/len(l_succes),2),
       "mm_reward" : round(sum(l_mean_reward)/len(l_mean_reward),2),
       "mm_shots" : round(sum(l_mean_shots)/len(l_mean_shots),2),
       "mm_tics" : round(sum(l_mean_tics)/len(l_mean_tics),2)
    }

données_modèles = {}

l_succes = []
l_mean_reward = []
l_mean_shots = []
l_mean_tics = []

modèles = []
for i in range(len(liste_sommaires)):
    with open(liste_sommaires[i], 'r') as f:
        d = json.load(f)
    modèle = d["model"]
    if modèle not in modèles:
        if i != 0:
            with open(liste_sommaires[i-1], 'r') as f:
                d2 = json.load(f)
            exploiter_listes(d2["model"]) 
        assert d["episodes"]>=250
        modèles.append(modèle)
        reinit_listes()
        l_succes.append(d["successes"])
        l_mean_reward.append(d["mean_reward"])
        l_mean_shots.append(d["mean_shots"])
        l_mean_tics.append(d["mean_tics"])
    else :
        l_succes.append(d["successes"])
        l_mean_reward.append(d["mean_reward"])
        l_mean_shots.append(d["mean_shots"])
        l_mean_tics.append(d["mean_tics"])

exploiter_listes(modèle)

#On montre chaque stat (moyenne) des 5 meilleurs modèles (définis par leur avg succes) et l'aléatoire
# Donc 1 diapo par stat

top_modèles = sorted(données_modèles,key=lambda k: données_modèles[k]["m_succes"],
                     reverse=True)[0:5]
modèles_à_prés = top_modèles.append("random_baseline")
valeur_modèle = lambda k : np.array([données_modèles[mod][k] for mod in top_modèles])



#Succès
fig, ax = plt.subplots()
figManager = plt.get_current_fig_manager()
figManager.window.showMaximized()
faux_bas=120
ax.bar(top_modèles,valeur_modèle("m_succes")-faux_bas,bottom=faux_bas)
ax.set_ylabel('Nombre de succès')
ax.set_title('Nombre de succès selon les modèles')
plt.show()

#Récompenses
fig, ax = plt.subplots()
figManager = plt.get_current_fig_manager()
figManager.window.showMaximized()
ax.bar(top_modèles,valeur_modèle("mm_reward"))
ax.set_ylabel('Moyenne des récompenses')
ax.set_title('Moyenne des récompenses selon les modèles')
plt.show()

#Tirs
fig, ax = plt.subplots()
figManager = plt.get_current_fig_manager()
figManager.window.showMaximized()
ax.bar(top_modèles,valeur_modèle("mm_shots"))
ax.set_ylabel('Nombre moyen de tirs')
ax.set_title('Nombre moyen de tirs selon les modèles')
plt.show()

#Tics
fig, ax = plt.subplots()
figManager = plt.get_current_fig_manager()
figManager.window.showMaximized()
ax.bar(top_modèles,valeur_modèle("mm_tics"))
ax.set_ylabel('Tics moyen')
ax.set_title('Nombre moyen de tics par épisode')
plt.show()


# -> récompense moyenne au cours de l’entraînement ;
df = pd.read_csv('results/dqn_v1.2_metrics.csv')
fig, ax = plt.subplots()
figManager = plt.get_current_fig_manager()
figManager.window.showMaximized()
plt.plot(df["episode"],df["total_reward"],'+')
ax.set_xlabel('Épisodes')
ax.set_ylabel('Récompense')
ax.set_title("Récompenses au fil du temps pendant l'apprentissage de l'algorithme")
plt.show()

#  -> taux de réussite -> redondant avec  nb de succès non ?
#  -> comparaison avant/après. -> déjà fait avec l'aléatoire
#  -> nb de kills au fil du/des entrainements
fig, ax = plt.subplots()
figManager = plt.get_current_fig_manager()
figManager.window.showMaximized()
#plt.plot(df["episode"],df["kill_count"],'+')
#Faire un simple plot est trop confus, je découpe par 10 épisodes
x=np.linspace(1, 491,50)
y=[df["kill_count"][int(i-1):int(i+9)].mean() for i in x]
plt.plot(x,y)
ax.set_xlabel('Épisodes')
ax.set_ylabel('Kills')
ax.set_title("Récompenses au fil du temps pendant l'apprentissage de l'algorithme (lissé par tranche de 10 épisodes)")
plt.show()


#On zoome sur les stats du meilleur -> plt avec toutes ses stats (comparées au deuxième meilleur)
top2 = top_modèles[0:2]
valeur_top2 = lambda k : np.array([données_modèles[mod][k] for mod in top2])

fig, axs = plt.subplots(2, 2)
figManager = plt.get_current_fig_manager()
figManager.window.showMaximized()

stat = "m_succes"
faux_bas = valeur_top2(stat)[1]*0.98
axs[0][0].bar(top2,valeur_top2(stat)-faux_bas,bottom=faux_bas)
axs[0][0].set_ylabel('Épisodes réussis')
axs[0][0].set_title('Épisodes réussis (sur 250)')

stat = "mm_reward"
faux_bas = valeur_top2(stat)[1]*0.95
axs[0][1].bar(top2,valeur_top2(stat)-faux_bas,bottom=faux_bas)
axs[0][1].set_ylabel('Récompense moyenne')
axs[0][1].set_title('Récompenses moyennes')

stat = "mm_shots"
faux_bas = valeur_top2(stat)[0]*0.95
axs[1][0].bar(top2,valeur_top2(stat)-faux_bas,bottom=faux_bas)
axs[1][0].set_ylabel('Tir moyen')
axs[1][0].set_title('Tir moyen par épisode')

stat = "mm_tics"
faux_bas = valeur_top2(stat)[0]*0.95
axs[1][1].bar(top2,valeur_top2(stat)-faux_bas,bottom=faux_bas)
axs[1][1].set_ylabel('Nb de tics')
axs[1][1].set_title('Temps pour tuer un monstre (35 tics = 1 sec)')

plt.show()

#Ensuite vidéo
















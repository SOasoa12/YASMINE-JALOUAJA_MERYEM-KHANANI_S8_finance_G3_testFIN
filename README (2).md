# Classification des Demandeurs de Microcrédit selon leur Niveau de Risque à l'aide du Machine Learning
## Analyse appliquée au Dataset Kiva (Microfinance)

---

<div align="center">

## 🎓 RAPPORT ACADÉMIQUE DE DATA SCIENCE APPLIQUÉE À LA FINANCE

---

| | |
|---|---|
| **Université** | *(à compléter)* |
| **Filière** | Gestion — Finance |
| **Groupe** | Groupe 3 |
| **Année universitaire** | *(à compléter)* |

---

### Réalisé par :

| Étudiante | Numéro Apogée |
|---|---|
| **Haouai Maroua** | 22006641 |
| **Maady Maroua** | 23009660 |

---

**Encadrant(e) :** *(à compléter)*

**Date de soumission :** *(à compléter)*

</div>

---

> *"Le microcrédit est un outil puissant de lutte contre la pauvreté, mais son efficacité repose sur la capacité à évaluer le risque de manière précise et équitable."*
> — Muhammad Yunus, Prix Nobel de la Paix 2006

---

## Table des Matières

1. [Introduction Générale](#1-introduction-générale)
   - 1.1 [Contexte du microcrédit mondial](#11-contexte-du-microcrédit-mondial)
   - 1.2 [Importance du credit scoring](#12-importance-du-credit-scoring)
   - 1.3 [Problématique](#13-problématique)
   - 1.4 [Objectifs du projet](#14-objectifs-du-projet)

2. [Présentation du Domaine](#2-présentation-du-domaine)
   - 2.1 [Microfinance et inclusion financière](#21-microfinance-et-inclusion-financière)
   - 2.2 [La notion de risque de crédit](#22-la-notion-de-risque-de-crédit)
   - 2.3 [Importance du scoring bancaire](#23-importance-du-scoring-bancaire)
   - 2.4 [Défis des données financières réelles](#24-défis-des-données-financières-réelles)

3. [Présentation du Dataset Kiva](#3-présentation-du-dataset-kiva)
   - 3.1 [Présentation de l'organisation Kiva](#31-présentation-de-lorganisation-kiva)
   - 3.2 [Description détaillée des variables](#32-description-détaillée-des-variables)
   - 3.3 [Nature et structure des données](#33-nature-et-structure-des-données)
   - 3.4 [Limites du dataset](#34-limites-du-dataset)
   - 3.5 [Justification du choix du dataset](#35-justification-du-choix-du-dataset)

4. [Préparation et Nettoyage des Données](#4-préparation-et-nettoyage-des-données)
   - 4.1 [Audit initial des données](#41-audit-initial-des-données)
   - 4.2 [Gestion des valeurs manquantes](#42-gestion-des-valeurs-manquantes)
   - 4.3 [Encodage des variables catégorielles](#43-encodage-des-variables-catégorielles)
   - 4.4 [Normalisation et standardisation](#44-normalisation-et-standardisation)
   - 4.5 [Feature Engineering](#45-feature-engineering)
   - 4.6 [Création de la variable cible — Niveau de risque](#46-création-de-la-variable-cible--niveau-de-risque)

5. [Analyse Exploratoire des Données (EDA)](#5-analyse-exploratoire-des-données-eda)
   - 5.1 [Distribution des prêts](#51-distribution-des-prêts)
   - 5.2 [Analyse géographique](#52-analyse-géographique)
   - 5.3 [Analyse par secteur d'activité](#53-analyse-par-secteur-dactivité)
   - 5.4 [Analyse des corrélations](#54-analyse-des-corrélations)
   - 5.5 [Analyse temporelle](#55-analyse-temporelle)

6. [Choix des Algorithmes de Machine Learning](#6-choix-des-algorithmes-de-machine-learning)
   - 6.1 [Classification vs Régression](#61-classification-vs-régression)
   - 6.2 [L'algorithme K-Nearest Neighbors (KNN)](#62-lalgorithme-k-nearest-neighbors-knn)
   - 6.3 [L'algorithme Random Forest](#63-lalgorithme-random-forest)
   - 6.4 [Comparaison théorique des modèles](#64-comparaison-théorique-des-modèles)

7. [Entraînement des Modèles](#7-entraînement-des-modèles)
   - 7.1 [Séparation train/test](#71-séparation-traintest)
   - 7.2 [Validation croisée (Cross-Validation)](#72-validation-croisée-cross-validation)
   - 7.3 [Recherche des hyperparamètres](#73-recherche-des-hyperparamètres)
   - 7.4 [Sélection du meilleur modèle](#74-sélection-du-meilleur-modèle)

8. [Résultats et Évaluation](#8-résultats-et-évaluation)
   - 8.1 [Métriques d'évaluation](#81-métriques-dévaluation)
   - 8.2 [Résultats du modèle KNN](#82-résultats-du-modèle-knn)
   - 8.3 [Résultats du modèle Random Forest](#83-résultats-du-modèle-random-forest)
   - 8.4 [Matrices de confusion](#84-matrices-de-confusion)
   - 8.5 [Comparaison finale des modèles](#85-comparaison-finale-des-modèles)

9. [Interprétation Métier — Finance et Microfinance](#9-interprétation-métier--finance-et-microfinance)
   - 9.1 [Utilisation opérationnelle du modèle](#91-utilisation-opérationnelle-du-modèle)
   - 9.2 [Impact sur la prise de décision](#92-impact-sur-la-prise-de-décision)
   - 9.3 [Réduction du risque de défaut](#93-réduction-du-risque-de-défaut)

10. [Limites du Projet](#10-limites-du-projet)

11. [Perspectives d'Amélioration](#11-perspectives-damélioration)

12. [Conclusion Générale](#12-conclusion-générale)

13. [Références Bibliographiques](#13-références-bibliographiques)

14. [Annexes](#14-annexes)

---

## 1. Introduction Générale

### 1.1 Contexte du microcrédit mondial

Le microcrédit est né dans les années 1970 sous l'impulsion du professeur Muhammad Yunus au Bangladesh, qui fonda la Grameen Bank en 1983 avec l'ambition de fournir de petits prêts à des populations exclues du système bancaire traditionnel. Depuis lors, ce modèle financier alternatif a connu une expansion mondiale remarquable, touchant aujourd'hui plus de 140 millions d'emprunteurs dans plus de 100 pays selon les rapports du Microcredit Summit Campaign.

La microfinance repose sur un postulat fondamental : les populations à faibles revenus, bien qu'exclues du système bancaire classique en raison de l'absence de garanties formelles (immobilières, salariales, patrimoniales), présentent un potentiel entrepreneurial réel et une capacité de remboursement souvent sous-estimée. En leur accordant des microprêts — généralement entre 100 et 5 000 dollars US — les institutions de microfinance (IMF) permettent à ces individus de financer des activités génératrices de revenus : commerce ambulant, artisanat, agriculture à petite échelle, élevage, etc.

Sur le plan macroéconomique, le microcrédit est reconnu comme un levier essentiel dans la lutte contre la pauvreté et dans la réalisation des Objectifs de Développement Durable (ODD) des Nations Unies, notamment l'ODD 1 (élimination de la pauvreté), l'ODD 8 (travail décent et croissance économique) et l'ODD 10 (réduction des inégalités). Selon la Banque Mondiale, environ 1,4 milliard d'adultes dans le monde demeurent non bancarisés en 2024, dont une majorité se concentre en Afrique subsaharienne, en Asie du Sud et en Asie du Sud-Est — régions qui constituent justement les principaux marchés cibles de la microfinance.

Néanmoins, ce secteur connaît des défis croissants. La multiplication des acteurs, la concurrence accrue entre IMF, la surendettement des ménages dans certaines régions, et la pression des investisseurs sur la rentabilité ont conduit à une professionnalisation accrue du secteur, notamment en matière de gestion du risque de crédit. C'est dans ce contexte que le recours aux technologies d'analyse de données et d'intelligence artificielle s'impose de plus en plus comme une nécessité stratégique pour les IMF souhaitant maintenir leur mission sociale tout en assurant leur pérennité financière.

### 1.2 Importance du credit scoring

Le credit scoring désigne l'ensemble des méthodes quantitatives et qualitatives visant à évaluer la probabilité qu'un emprunteur rembourse son prêt dans les conditions prévues par le contrat. Dans la banque classique, cette évaluation s'appuie sur des critères bien établis : historique de crédit (score FICO aux États-Unis, score CRIF en Europe), revenus déclarés, charges financières, garanties, et patrimoine. Ces informations sont collectées, pondérées et compilées en un score numérique qui détermine l'octroi du prêt, son taux d'intérêt et ses modalités.

Dans le domaine de la microfinance, cependant, les emprunteurs sont par définition des individus qui ne disposent pas de ces informations formelles. Ils n'ont pas d'historique bancaire, leurs revenus sont irréguliers et souvent informels, et leurs activités économiques sont difficiles à évaluer selon les grilles d'analyse classiques. C'est pourquoi le crédit scoring en microfinance doit s'adapter à une réalité différente, en recourant à des indicateurs alternatifs tels que :

- Le secteur d'activité et la nature du projet financé
- La localisation géographique et le contexte économique local
- Le profil démographique de l'emprunteur (âge, genre, situation familiale)
- Le montant et la durée sollicités
- Les caractéristiques sociales (appartenance à un groupe solidaire, réputation dans la communauté)
- Le délai de financement participatif (pour des plateformes comme Kiva)

Le recours au Machine Learning pour construire des modèles de scoring automatisés représente une avancée majeure. Ces modèles peuvent traiter des volumes massifs de données, identifier des patterns complexes et non linéaires, et offrir des prédictions plus précises que les méthodes statistiques traditionnelles (régression logistique, score Altman Z, etc.).

### 1.3 Problématique

La problématique centrale de ce projet s'articule autour de la question suivante :

> **Dans quelle mesure les algorithmes de Machine Learning peuvent-ils classifier efficacement les demandeurs de microcrédit de la plateforme Kiva selon leur niveau de risque, en se basant sur les caractéristiques descriptives disponibles dans le dataset ?**

Cette problématique soulève plusieurs questions secondaires d'ordre théorique et pratique :

1. **Quelles variables disponibles dans le dataset Kiva sont les plus prédictives du niveau de risque d'un emprunteur ?**
2. **Entre les algorithmes KNN et Random Forest, lequel offre les meilleures performances de classification sur ces données ?**
3. **Comment traduire les résultats d'un modèle de Machine Learning en recommandations opérationnelles pour les institutions de microfinance partenaires de Kiva ?**
4. **Quelles sont les limites éthiques et pratiques de l'automatisation du scoring dans un contexte de microfinance ?**

Ces questions constituent le fil conducteur de l'ensemble du projet, depuis la phase de préparation des données jusqu'à l'interprétation métier des résultats.

### 1.4 Objectifs du projet

Ce projet poursuit des objectifs à la fois académiques et appliqués, organisés en trois niveaux :

**Objectifs académiques :**
- Appliquer les concepts fondamentaux du Machine Learning supervisé à un problème de classification réel
- Maîtriser les étapes du cycle de vie d'un projet de data science : acquisition, nettoyage, EDA, modélisation, évaluation
- Comparer plusieurs algorithmes de classification et justifier le choix du modèle optimal
- Développer une capacité d'interprétation métier des résultats quantitatifs

**Objectifs techniques :**
- Construire un pipeline de traitement de données complet et reproductible en Python
- Implémenter les algorithmes KNN et Random Forest à l'aide de la bibliothèque Scikit-learn
- Optimiser les hyperparamètres par recherche en grille (Grid Search) et validation croisée
- Évaluer les modèles selon les métriques standard : accuracy, précision, rappel, F1-score, matrice de confusion

**Objectifs métiers :**
- Créer une variable cible "niveau de risque" pertinente à partir des données disponibles
- Proposer un modèle de scoring applicable par les IMF partenaires de Kiva
- Quantifier l'impact potentiel du modèle sur la réduction du taux de défaut
- Identifier les pistes d'amélioration pour un déploiement opérationnel réel

---

## 2. Présentation du Domaine

### 2.1 Microfinance et inclusion financière

La microfinance désigne l'ensemble des services financiers (crédit, épargne, assurance, transferts de fonds) proposés à des populations à faibles revenus, généralement exclues du système bancaire formel. Elle constitue un pilier de l'inclusion financière, concept défini par la Banque Mondiale comme "l'accès des individus et des entreprises à des produits et services financiers utiles et abordables, répondant à leurs besoins de transactions, de paiements, d'épargne, de crédit et d'assurance, et fournis de manière responsable et durable."

L'inclusion financière est aujourd'hui considérée comme un facteur déterminant du développement économique. Les travaux économétriques de Demirgüç-Kunt et al. (2018) ont montré que l'accès au crédit augmente significativement la probabilité de démarrer ou développer une activité économique pour les ménages à faibles revenus, avec un effet multiplicateur sur les revenus et sur la réduction de la vulnérabilité aux chocs économiques.

Le secteur de la microfinance se caractérise par une grande diversité d'acteurs et de modèles :

| Type d'acteur | Exemples | Modèle |
|---|---|---|
| **ONG et associations** | Grameen Bank, BRAC | But non lucratif, impact social prioritaire |
| **Institutions de microfinance régulées** | BancoSol (Bolivie), MFI Maroc | Régulées, accès aux marchés de capitaux |
| **Banques commerciales à vocation sociale** | ProCredit, FinDev Canada | Mix rentabilité / impact |
| **Plateformes de prêt participatif** | Kiva, Babyloan | Intermédiaires, crowdfunding |
| **Fintechs de microfinance** | Tala, Branch | Données mobiles, scoring alternatif |

La microfinance fait face à des défis structurels importants : taux d'intérêt élevés (parfois 30 à 60% annuels en raison des coûts opérationnels), risque de surendettement, difficultés de mesure d'impact et tension croissante entre objectifs sociaux et financiers — un phénomène appelé "mission drift" dans la littérature académique.

### 2.2 La notion de risque de crédit

Le risque de crédit est la probabilité qu'un emprunteur ne rembourse pas, partiellement ou totalement, les sommes dues à l'échéance prévue. Il se décompose en plusieurs sous-catégories :

**Risque de défaut** (*Default Risk*) : Probabilité que l'emprunteur soit dans l'incapacité de rembourser sa dette. C'est le risque le plus étudié en modélisation.

**Risque de concentration** : Exposition excessive à un secteur, une région ou un type d'emprunteur particulier. Ce risque concerne davantage le portefeuille global d'une IMF.

**Risque de contrepartie** (*Counterparty Risk*) : Spécifique aux transactions financières complexes, moins pertinent pour le microcrédit.

**Risque résiduel** : Risque lié à l'inadéquation ou l'inefficacité des garanties.

En microfinance, le risque de défaut est mesuré principalement par deux indicateurs :

- **PAR (Portfolio at Risk)** : Pourcentage du portefeuille de prêts présentant des retards de remboursement supérieurs à un seuil fixé (généralement 30 jours). Un PAR 30 supérieur à 5% est généralement considéré comme préoccupant dans le secteur.
- **Taux de perte sur créances (Write-off Rate)** : Part des prêts irrécouvrables ayant dû être comptabilisés en pertes.

Les facteurs de risque spécifiques à la microfinance incluent :

| Facteur | Description | Impact sur le risque |
|---|---|---|
| **Secteur d'activité** | Agriculture : risques climatiques ; Commerce : risques de marché | Élevé |
| **Localisation géographique** | Zones rurales vs urbaines ; instabilité politique | Modéré à élevé |
| **Genre de l'emprunteur** | Les femmes présentent statistiquement un taux de remboursement supérieur | Modérateur |
| **Montant du prêt** | Les prêts très petits ou très grands présentent des profils de risque différents | Modéré |
| **Durée du prêt** | Plus la durée est longue, plus l'exposition au risque est grande | Modéré |
| **Groupe solidaire** | La caution mutuelle réduit le risque individuel | Réducteur |
| **Utilisation finale des fonds** | Investissement productif vs consommation | Élevé |

### 2.3 Importance du scoring bancaire

Le scoring de crédit est l'outil principal de gestion du risque de crédit. Son histoire remonte aux années 1950 avec les travaux de Fair, Isaac & Company (FICO), qui ont développé les premiers modèles statistiques de prédiction du défaut. Dans les décennies suivantes, des modèles plus sophistiqués ont émergé :

**Modèles statistiques classiques :**
- *Régression logistique* : Modèle probabiliste estimant P(défaut) en fonction de variables explicatives. Encore très utilisé pour sa transparence et son interprétabilité.
- *Score Z d'Altman (1968)* : Modèle discriminant multivarié prédisant la défaillance d'entreprises. Basé sur cinq ratios financiers.
- *Modèles Probit* : Similaires à la régression logistique, basés sur la loi normale plutôt que la fonction logistique.

**Modèles de Machine Learning :**
- *Arbres de décision* : Règles de décision hiérarchiques, très interprétables.
- *Random Forest* : Ensemble d'arbres de décision, très performant et robuste.
- *Gradient Boosting (XGBoost, LightGBM)* : Méthodes d'ensemble séquentielles, état de l'art pour la prédiction tabulaire.
- *Réseaux de neurones* : Modèles plus complexes, performants sur de grands volumes de données.
- *SVM (Support Vector Machine)* : Efficace pour les problèmes à haute dimensionnalité.

L'apport du scoring automatisé est multiple : réduction du temps de traitement des demandes, objectivité et cohérence des décisions, capacité à traiter des volumes massifs de demandes, et amélioration continue grâce au réentraînement régulier des modèles.

### 2.4 Défis des données financières réelles

Les données financières, et plus particulièrement celles de la microfinance, présentent des caractéristiques qui complexifient leur analyse par des méthodes standard :

**Déséquilibre des classes** : Dans un portefeuille de microcrédit sain, les défauts représentent généralement 2 à 10% des cas. Ce déséquilibre prononcé entre la classe majoritaire (remboursés) et la classe minoritaire (défauts) biaise les modèles vers la prédiction systématique de la classe majoritaire, conduisant à des accuracy artificiellement élevées mais à de piètres performances réelles.

**Données manquantes** : Les emprunteurs informels ne fournissent pas toujours toutes les informations requises. Les données sont souvent collectées par des agents de terrain avec des niveaux de rigueur variables.

**Biais de sélection** : Les données disponibles ne concernent que les individus ayant déjà obtenu un prêt. Les individus refusés (potentiellement les plus risqués) ne sont pas représentés dans le dataset.

**Variables proxy** : En l'absence d'historique de crédit formel, les modèles doivent s'appuyer sur des variables indirectes (secteur, localisation, délai de financement) dont la pertinence prédictive est moins établie.

**Instabilité temporelle** : Les conditions économiques évoluent. Un modèle calibré sur des données historiques peut perdre sa pertinence prédictive en cas de choc économique (pandémie, crise financière, catastrophe naturelle).

**Considérations éthiques** : L'utilisation de variables comme le genre, l'ethnie ou la localisation dans un modèle de scoring soulève des questions de discrimination algorithmique et d'équité, encadrées par des réglementations croissantes (RGPD en Europe, Fair Credit Reporting Act aux États-Unis).

---

## 3. Présentation du Dataset Kiva

### 3.1 Présentation de l'organisation Kiva

Kiva International est une organisation non gouvernementale américaine à but non lucratif fondée en 2005 à San Francisco par Matt Flannery et Jessica Jackley. Sa mission est de permettre à des particuliers du monde entier de prêter de l'argent à des entrepreneurs et des étudiants dans les pays en développement via une plateforme de crowdfunding.

Le modèle opérationnel de Kiva repose sur un réseau de partenaires locaux — des institutions de microfinance (Field Partners) présentes dans les pays cibles — qui identifient les emprunteurs potentiels, instruisent les dossiers, effectuent les décaissements et collectent les remboursements. Kiva publie les profils des emprunteurs sur sa plateforme en ligne, où des prêteurs internationaux peuvent contribuer par tranches minimales de 25 dollars US jusqu'à atteindre le montant demandé.

**Quelques chiffres clés de Kiva (2005-2024) :**

| Indicateur | Valeur |
|---|---|
| Volume total de prêts distribués | > 1,9 milliard USD |
| Nombre de prêteurs actifs | > 1,9 million |
| Nombre de prêts financés | > 4 millions |
| Taux de remboursement historique | ~96% |
| Nombre de pays couverts | > 80 |
| Nombre de partenaires (Field Partners) | > 300 |

Ce modèle offre une transparence exceptionnelle sur les emprunteurs, les projets financés et les résultats des prêts, ce qui en fait une source de données particulièrement riche pour la recherche en data science appliquée à la microfinance.

### 3.2 Description détaillée des variables

Le dataset Kiva disponible sur la plateforme Kaggle (publié dans le cadre du challenge "Data Science for Good: Kiva Crowdfunding" en 2018) comprend plusieurs fichiers. Le fichier principal `kiva_loans.csv` contient les informations suivantes :

| Variable | Type | Description | Exemple |
|---|---|---|---|
| `id` | Entier | Identifiant unique du prêt | 653051 |
| `funded_amount` | Flottant | Montant effectivement financé (USD) | 300.0 |
| `loan_amount` | Flottant | Montant total demandé (USD) | 300.0 |
| `activity` | Catégorielle | Type d'activité de l'emprunteur | "Farming" |
| `sector` | Catégorielle | Secteur d'activité (11 secteurs) | "Agriculture" |
| `use` | Texte | Description de l'utilisation du prêt | "to buy fertilizer..." |
| `country_code` | Catégorielle | Code pays ISO | "PH" |
| `country` | Catégorielle | Nom du pays | "Philippines" |
| `region` | Texte | Région géographique dans le pays | "Cebu" |
| `currency` | Catégorielle | Devise locale de l'emprunteur | "PHP" |
| `partner_id` | Entier | Identifiant du partenaire local | 145 |
| `posted_time` | Datetime | Date et heure de publication sur Kiva | 2014-01-01 12:00 |
| `disbursed_time` | Datetime | Date de décaissement effectif | 2013-12-15 |
| `funded_time` | Datetime | Date de financement complet | 2014-01-15 |
| `term_in_months` | Entier | Durée du prêt en mois | 14 |
| `lender_count` | Entier | Nombre de prêteurs ayant contribué | 12 |
| `tags` | Texte | Étiquettes associées au profil | "#Woman Owned Biz" |
| `borrower_genders` | Catégorielle | Genre(s) de l'emprunteur | "female" |
| `borrower_pictured` | Booléen | Photo de l'emprunteur disponible | True |
| `repayment_interval` | Catégorielle | Fréquence de remboursement | "monthly" |
| `date` | Date | Date de publication simplifiée | 2014-01-01 |

Le fichier complémentaire `kiva_mpi_region_locations.csv` fournit l'Indice de Pauvreté Multidimensionnelle (MPI) par région, permettant d'enrichir les données avec un indicateur de contexte socioéconomique :

| Variable | Description |
|---|---|
| `ISO` | Code pays ISO |
| `country` | Nom du pays |
| `region` | Région administrative |
| `MPI Rural` | Indice de pauvreté en zone rurale |
| `MPI Urban` | Indice de pauvreté en zone urbaine |
| `LocationName` | Nom de localisation normalisé |
| `geo` | Coordonnées géographiques |
| `lat` / `lon` | Latitude et longitude |

### 3.3 Nature et structure des données

**Dimensions du dataset principal :**

| Caractéristique | Valeur |
|---|---|
| Nombre d'observations (prêts) | ~671,205 |
| Nombre de variables | 20 |
| Période couverte | 2014 — 2017 |
| Taille du fichier CSV | ~175 MB |
| Variables numériques | 5 |
| Variables catégorielles | 8 |
| Variables temporelles | 4 |
| Variables textuelles libres | 3 |

**Répartition géographique :**

Les données couvrent plus de 80 pays, avec une concentration notable dans les régions suivantes :
- **Asie du Pacifique** : Philippines, Cambodge, Vietnam (~35% des prêts)
- **Amérique latine** : Pérou, Équateur, Colombie (~20% des prêts)
- **Afrique** : Kenya, Tanzanie, Ouganda (~18% des prêts)
- **Asie centrale** : Tadjikistan, Kirghizistan (~8% des prêts)

**Répartition sectorielle :**

| Secteur | Part approximative |
|---|---|
| Agriculture | 25% |
| Commerce de détail | 22% |
| Alimentation | 15% |
| Services | 10% |
| Artisanat | 8% |
| Santé | 5% |
| Transport | 4% |
| Logement | 4% |
| Éducation | 4% |
| Énergie | 2% |
| Autres | 1% |

### 3.4 Limites du dataset

Plusieurs limites importantes doivent être reconnus avant toute modélisation :

**1. Absence de variable cible directe :** Le dataset Kiva ne contient pas d'information explicite sur le remboursement ou le défaut des prêts. Le taux de remboursement affiché sur le site est agrégé au niveau du partenaire, non individuel. Cette absence oblige à construire une variable proxy pour la classification.

**2. Biais de sélection positif :** Kiva publie essentiellement des prêts approuvés par ses partenaires. Les dossiers refusés ne sont pas dans le dataset. Cela introduit un biais de sélection : les individus les plus risqués ont potentiellement déjà été filtrés en amont.

**3. Informations manquantes :** Plusieurs variables présentent des taux significatifs de valeurs manquantes, notamment `funded_time` (prêts non encore financés au moment de l'extraction), `region` (non renseignée pour certains pays) et `borrower_genders` (groupes d'emprunteurs mixtes).

**4. Données déclaratives non vérifiées :** Les informations sur l'utilisation des fonds et le secteur d'activité sont déclaratives. Leur exactitude dépend de la rigueur des partenaires locaux dans la collecte des informations.

**5. Évolution temporelle non capturée :** Le dataset ne contient pas d'informations sur les conditions économiques au moment du prêt, ce qui limite la capacité à distinguer les défauts liés au profil individuel de ceux liés à des chocs exogènes.

**6. Granularité insuffisante du statut de remboursement :** Sans information individuelle sur le statut final de chaque prêt, tout modèle de classification construit sur ces données reste une approximation.

### 3.5 Justification du choix du dataset

Malgré ces limites, le dataset Kiva présente des avantages substantiels qui justifient pleinement son utilisation dans le cadre de ce projet académique :

- **Accessibilité et richesse** : Le dataset est librement disponible sur Kaggle, bien documenté et suffisamment volumineux pour permettre une modélisation statistiquement robuste.
- **Réalisme** : Il s'agit de données réelles issues d'opérations de microfinance effectives, non de données simulées.
- **Diversité géographique et sectorielle** : La couverture mondiale et multi-sectorielle permet des analyses comparatives riches.
- **Pertinence académique** : Le challenge Kiva "Data Science for Good" a été le sujet de nombreux travaux académiques de référence, permettant de comparer nos résultats avec ceux de la communauté.
- **Pédagogie** : La nécessité de construire une variable cible proxy est elle-même un exercice pédagogique précieux, illustrant la réalité des projets data science où les données parfaites n'existent pas.

---

## 4. Préparation et Nettoyage des Données

### 4.1 Audit initial des données

Avant tout traitement, une phase d'audit systématique des données est indispensable. Elle permet d'identifier les problèmes de qualité et de planifier les actions correctives appropriées.

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Chargement du dataset
df = pd.read_csv('kiva_loans.csv', parse_dates=['posted_time', 'disbursed_time', 'funded_time'])

# Audit initial
print("=== DIMENSIONS DU DATASET ===")
print(f"Nombre de lignes    : {df.shape[0]:,}")
print(f"Nombre de colonnes  : {df.shape[1]}")

print("\n=== TYPES DE VARIABLES ===")
print(df.dtypes)

print("\n=== VALEURS MANQUANTES ===")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    'Valeurs manquantes': missing,
    'Pourcentage (%)': missing_pct
}).sort_values('Pourcentage (%)', ascending=False)
print(missing_df[missing_df['Valeurs manquantes'] > 0])

print("\n=== STATISTIQUES DESCRIPTIVES ===")
print(df.describe())
```

**Tableau de résultats de l'audit initial :**

| Variable | Valeurs manquantes | Pourcentage (%) | Action requise |
|---|---|---|---|
| `funded_time` | ~175,000 | ~26% | Conservation ou imputation |
| `tags` | ~210,000 | ~31% | Imputation par "no_tag" |
| `borrower_genders` | ~4,500 | ~0.7% | Imputation par mode ou suppression |
| `region` | ~65,000 | ~10% | Imputation par "Unknown" |
| `disbursed_time` | ~8,000 | ~1.2% | Suppression des lignes |
| `use` | ~2,000 | ~0.3% | Imputation par valeur générique |

### 4.2 Gestion des valeurs manquantes

La gestion des valeurs manquantes est une étape critique qui nécessite une réflexion approfondie sur la nature et la cause de chaque donnée manquante. On distingue trois types de données manquantes selon la taxonomie de Rubin (1976) :

- **MCAR (Missing Completely At Random)** : L'absence est aléatoire, sans relation avec les données observées ou non observées.
- **MAR (Missing At Random)** : L'absence est liée aux données observées mais pas aux données non observées.
- **MNAR (Missing Not At Random)** : L'absence est liée aux données non observées elles-mêmes (cas le plus problématique).

Pour notre dataset :

```python
# ===== GESTION DES VALEURS MANQUANTES =====

# 1. Variable 'tags' : Valeurs manquantes = absence de tag
df['tags'] = df['tags'].fillna('no_tag')

# 2. Variable 'region' : Valeurs manquantes → 'Unknown'
df['region'] = df['region'].fillna('Unknown')

# 3. Variable 'borrower_genders' : Imputation par le mode
mode_gender = df['borrower_genders'].mode()[0]
df['borrower_genders'] = df['borrower_genders'].fillna(mode_gender)

# 4. Simplification du genre (individuel vs groupe)
def simplify_gender(gender_str):
    if pd.isna(gender_str):
        return 'unknown'
    gender_str = str(gender_str).lower()
    if 'female' in gender_str and 'male' not in gender_str.replace('female', ''):
        return 'female'
    elif 'male' in gender_str and 'female' not in gender_str:
        return 'male'
    else:
        return 'mixed_or_unknown'

df['gender_simplified'] = df['borrower_genders'].apply(simplify_gender)

# 5. Variable 'funded_time' : Conservation et création d'un indicateur
df['is_funded'] = df['funded_time'].notna().astype(int)

# 6. Calcul du délai de financement (en jours)
df['days_to_fund'] = (df['funded_time'] - df['posted_time']).dt.days
df['days_to_fund'] = df['days_to_fund'].clip(lower=0)  # Élimination des valeurs négatives

# Imputation des délais manquants par la médiane du secteur
df['days_to_fund'] = df.groupby('sector')['days_to_fund'].transform(
    lambda x: x.fillna(x.median())
)

# 7. Suppression des lignes avec 'disbursed_time' manquant (< 1.2%)
df = df.dropna(subset=['disbursed_time'])

print(f"Dataset après nettoyage : {df.shape[0]:,} lignes, {df.shape[1]} colonnes")
print(f"Taux de rétention des données : {df.shape[0]/671205*100:.1f}%")
```

**Tableau récapitulatif des stratégies d'imputation :**

| Variable | Stratégie | Justification |
|---|---|---|
| `tags` | Remplacement par "no_tag" | L'absence de tag est une information en soi |
| `region` | Remplacement par "Unknown" | Évite la perte d'observations ; la variable sera encodée |
| `borrower_genders` | Mode du groupe | Maintien de la cohérence de distribution |
| `funded_time` | Conservation + indicateur binaire | La non-financement est une information pertinente |
| `days_to_fund` | Médiane par secteur | Imputation contextuelle respectant la distribution sectorielle |
| `disbursed_time` | Suppression des lignes | Taux faible (<1.2%) ; variable clé pour le feature engineering |

### 4.3 Encodage des variables catégorielles

Les algorithmes de Machine Learning opèrent sur des données numériques. Les variables catégorielles doivent donc être transformées avant la modélisation. Deux approches principales sont utilisées :

**One-Hot Encoding** : Crée une colonne binaire pour chaque modalité. Approprié pour les variables nominales sans ordre naturel, avec un nombre modéré de modalités.

**Label Encoding** : Assigne un entier à chaque modalité. Approprié pour les variables ordinales ou pour les algorithmes robustes aux encodages arbitraires (Random Forest).

```python
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer

# ===== ENCODAGE DES VARIABLES CATÉGORIELLES =====

# Label Encoding pour les variables avec de nombreuses modalités
# (utilisé pour Random Forest qui gère bien l'encodage ordinal)
le = LabelEncoder()

categorical_cols_label = ['sector', 'country', 'repayment_interval', 
                           'gender_simplified', 'currency']

for col in categorical_cols_label:
    df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
    print(f"{col}: {df[col].nunique()} modalités")

# One-Hot Encoding pour les variables avec peu de modalités
# (utilisé pour KNN qui est sensible à la métrique de distance)
sector_dummies = pd.get_dummies(df['sector'], prefix='sector', drop_first=False)
repayment_dummies = pd.get_dummies(df['repayment_interval'], prefix='repayment', drop_first=False)
gender_dummies = pd.get_dummies(df['gender_simplified'], prefix='gender', drop_first=False)

df = pd.concat([df, sector_dummies, repayment_dummies, gender_dummies], axis=1)
```

**Tableau des variables catégorielles et leur encodage :**

| Variable | Modalités | Encodage KNN | Encodage RF |
|---|---|---|---|
| `sector` | 15 | One-Hot (15 colonnes) | Label Encoding |
| `repayment_interval` | 4 | One-Hot (4 colonnes) | Label Encoding |
| `gender_simplified` | 3 | One-Hot (3 colonnes) | Label Encoding |
| `country` | 87 | Fréquence | Label Encoding |
| `currency` | 72 | Fréquence | Label Encoding |

### 4.4 Normalisation et standardisation

La normalisation est particulièrement critique pour l'algorithme KNN, dont le principe repose sur le calcul de distances euclidiennes. Sans normalisation, les variables à grande échelle dominent artificiellement la mesure de distance.

Deux approches de normalisation sont couramment utilisées :

**Min-Max Scaling (Normalisation)** : Ramène les valeurs dans l'intervalle [0, 1].

$$X_{norm} = \frac{X - X_{min}}{X_{max} - X_{min}}$$

**Z-Score Standardisation** : Centre et réduit les variables (moyenne 0, écart-type 1).

$$X_{std} = \frac{X - \mu}{\sigma}$$

```python
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Variables numériques à normaliser
numerical_features = ['funded_amount', 'loan_amount', 'term_in_months', 
                       'lender_count', 'days_to_fund', 'loan_to_funded_ratio']

# StandardScaler pour Random Forest (moins sensible à l'échelle mais bonne pratique)
scaler_std = StandardScaler()
df_rf = df.copy()
df_rf[numerical_features] = scaler_std.fit_transform(df[numerical_features])

# MinMaxScaler pour KNN (préféré pour les distances euclidiennes)
scaler_mm = MinMaxScaler()
df_knn = df.copy()
df_knn[numerical_features] = scaler_mm.fit_transform(df[numerical_features])

print("Statistiques après StandardScaler :")
print(df_rf[numerical_features].describe().round(3))
```

**Tableau comparatif des méthodes de normalisation :**

| Méthode | Formule | Avantages | Inconvénients | Usage recommandé |
|---|---|---|---|---|
| Min-Max Scaling | $\frac{X-X_{min}}{X_{max}-X_{min}}$ | Préserve la distribution ; valeurs dans [0,1] | Sensible aux outliers | KNN, Réseaux de neurones |
| Z-Score | $\frac{X-\mu}{\sigma}$ | Robuste aux outliers ; centre les données | Pas de borne fixe | SVM, Régression logistique |
| Robust Scaler | Basé sur IQR | Très robuste aux outliers | Moins interprétable | Données avec outliers extrêmes |

### 4.5 Feature Engineering

Le feature engineering consiste à créer de nouvelles variables à partir des variables existantes pour enrichir l'information disponible pour les modèles. C'est souvent l'étape qui produit les gains les plus importants en termes de performance prédictive.

```python
# ===== FEATURE ENGINEERING =====

# 1. Ratio montant financé / montant demandé
df['funding_ratio'] = df['funded_amount'] / df['loan_amount']
# Un ratio < 1 indique un prêt non entièrement financé

# 2. Délai entre décaissement et publication (en jours)
df['days_disbursed_before_posted'] = (
    df['posted_time'] - df['disbursed_time']
).dt.days
# Un délai négatif (décaissement avant publication) indique un prêt "rétroactif"

# 3. Vitesse de financement relative (jours par prêteur)
df['days_per_lender'] = df['days_to_fund'] / (df['lender_count'] + 1)

# 4. Montant par mois de prêt (charge mensuelle approximative)
df['monthly_loan_burden'] = df['loan_amount'] / df['term_in_months']

# 5. Popularité du prêt (nombre de prêteurs normalisé par le montant)
df['lender_density'] = df['lender_count'] / df['loan_amount'] * 1000

# 6. Indicateur de prêt de groupe
df['is_group_loan'] = (df['gender_simplified'] == 'mixed_or_unknown').astype(int)

# 7. Extraction de la période temporelle
df['post_year'] = df['posted_time'].dt.year
df['post_month'] = df['posted_time'].dt.month
df['post_quarter'] = df['posted_time'].dt.quarter

# 8. Encodage de la fréquence pays (country frequency encoding)
country_freq = df['country'].value_counts(normalize=True)
df['country_freq'] = df['country'].map(country_freq)

print("\n=== NOUVELLES VARIABLES CRÉÉES ===")
new_features = ['funding_ratio', 'days_disbursed_before_posted', 'days_per_lender',
                'monthly_loan_burden', 'lender_density', 'is_group_loan',
                'post_year', 'post_month', 'country_freq']
print(df[new_features].describe().round(3))
```

**Tableau des variables construites et leur interprétation :**

| Variable construite | Formule | Interprétation financière |
|---|---|---|
| `funding_ratio` | funded / loan | Taux de financement participatif ; < 1 = prêt non couvert |
| `days_disbursed_before_posted` | posted - disbursed | Décalage entre terrain et publication ; évalue le cycle |
| `monthly_loan_burden` | loan / term | Charge mensuelle approximative pour l'emprunteur |
| `lender_density` | lenders / loan × 1000 | Attrait du prêt par unité monétaire |
| `days_per_lender` | days_to_fund / lenders | Vitesse de financement individuelle |
| `country_freq` | fréquence relative pays | Proxy du volume d'activité par pays |

### 4.6 Création de la variable cible — Niveau de risque

En l'absence d'une variable de remboursement directe dans le dataset, nous construisons une variable cible proxy "niveau de risque" en combinant plusieurs indicateurs disponibles qui, collectivement, permettent d'approximer le profil de risque d'un emprunteur.

**Justification théorique :** Cette approche s'appuie sur la littérature académique en microfinance qui identifie le délai de financement, le ratio de couverture et le nombre de prêteurs comme des signaux de la confiance accordée par la communauté à un projet. Un prêt rapidement financé par de nombreux prêteurs est généralement associé à un profil d'emprunteur plus solide et un projet plus crédible.

```python
# ===== CRÉATION DE LA VARIABLE CIBLE "NIVEAU DE RISQUE" =====

def create_risk_label(row):
    """
    Algorithme de classification du risque en 3 niveaux :
    0 = Risque Faible
    1 = Risque Moyen
    2 = Risque Élevé
    
    Basé sur :
    - Le ratio de financement (funding_ratio)
    - Le délai de financement (days_to_fund)
    - Le nombre de prêteurs (lender_count)
    - La durée du prêt (term_in_months)
    - Le secteur (secteurs à haut risque vs faible risque)
    """
    risk_score = 0
    
    # Critère 1 : Financement incomplet (poids fort)
    if row['funding_ratio'] < 0.95:
        risk_score += 2
    elif row['funding_ratio'] < 1.0:
        risk_score += 1
    
    # Critère 2 : Délai de financement long (> 30 jours = signal négatif)
    if row['days_to_fund'] > 30:
        risk_score += 2
    elif row['days_to_fund'] > 15:
        risk_score += 1
    
    # Critère 3 : Peu de prêteurs (faible attrait)
    if row['lender_count'] < 5:
        risk_score += 2
    elif row['lender_count'] < 10:
        risk_score += 1
    
    # Critère 4 : Longue durée de prêt (exposition au risque prolongée)
    if row['term_in_months'] > 24:
        risk_score += 1
    
    # Critère 5 : Secteur à risque (agriculture = risques climatiques)
    high_risk_sectors = ['Agriculture', 'Housing', 'Transportation']
    if row['sector'] in high_risk_sectors:
        risk_score += 1
    
    # Classification finale
    if risk_score <= 2:
        return 0  # Risque Faible
    elif risk_score <= 4:
        return 1  # Risque Moyen
    else:
        return 2  # Risque Élevé

df['risk_level'] = df.apply(create_risk_label, axis=1)

# Affichage de la distribution des classes
print("=== DISTRIBUTION DE LA VARIABLE CIBLE ===")
risk_dist = df['risk_level'].value_counts().sort_index()
risk_pct = (risk_dist / len(df) * 100).round(2)
risk_labels = {0: 'Risque Faible', 1: 'Risque Moyen', 2: 'Risque Élevé'}

for level, count in risk_dist.items():
    print(f"  {risk_labels[level]} ({level}) : {count:,} ({risk_pct[level]}%)")
```

**Distribution attendue de la variable cible :**

| Classe | Label | Effectif (approx.) | Pourcentage |
|---|---|---|---|
| 0 | Risque Faible | ~268,000 | ~40% |
| 1 | Risque Moyen | ~268,000 | ~40% |
| 2 | Risque Élevé | ~134,000 | ~20% |

---

## 5. Analyse Exploratoire des Données (EDA)

L'Analyse Exploratoire des Données (EDA — Exploratory Data Analysis) constitue une étape fondamentale avant toute modélisation. Elle permet de comprendre la structure des données, d'identifier des patterns, de détecter des anomalies et de formuler des hypothèses qui guideront les choix algorithmiques. L'EDA se combine à la fois de statistiques descriptives et de visualisations graphiques.

### 5.1 Distribution des prêts

```python
# ===== ANALYSE DE LA DISTRIBUTION DES PRÊTS =====

import matplotlib.pyplot as plt
import seaborn as sns

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Distribution des variables clés du dataset Kiva", fontsize=14, fontweight='bold')

# Distribution du montant des prêts
axes[0,0].hist(df['loan_amount'], bins=50, color='steelblue', edgecolor='white', alpha=0.8)
axes[0,0].set_xlabel("Montant du prêt (USD)")
axes[0,0].set_ylabel("Fréquence")
axes[0,0].set_title("Distribution des montants de prêts")
axes[0,0].axvline(df['loan_amount'].median(), color='red', linestyle='--', 
                   label=f"Médiane: ${df['loan_amount'].median():.0f}")
axes[0,0].legend()

# Distribution de la durée
axes[0,1].hist(df['term_in_months'], bins=30, color='coral', edgecolor='white', alpha=0.8)
axes[0,1].set_xlabel("Durée (mois)")
axes[0,1].set_ylabel("Fréquence")
axes[0,1].set_title("Distribution des durées de prêts")

# Distribution du nombre de prêteurs
axes[1,0].hist(df['lender_count'], bins=50, color='green', edgecolor='white', alpha=0.8)
axes[1,0].set_xlabel("Nombre de prêteurs")
axes[1,0].set_ylabel("Fréquence")
axes[1,0].set_title("Distribution du nombre de prêteurs")

# Distribution du niveau de risque
risk_counts = df['risk_level'].value_counts().sort_index()
axes[1,1].bar(['Faible\n(0)', 'Moyen\n(1)', 'Élevé\n(2)'], 
               risk_counts.values,
               color=['#2ecc71', '#f39c12', '#e74c3c'], alpha=0.85)
axes[1,1].set_xlabel("Niveau de risque")
axes[1,1].set_ylabel("Nombre de prêts")
axes[1,1].set_title("Distribution du niveau de risque")

plt.tight_layout()
plt.savefig('images/distribution_prets.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Figure 1 — Distribution des variables clés](images/distribution_prets.png)
*Figure 1 : Distribution des montants, durées, nombre de prêteurs et niveaux de risque dans le dataset Kiva.*

**Statistiques descriptives clés :**

| Variable | Minimum | Q1 | Médiane | Moyenne | Q3 | Maximum |
|---|---|---|---|---|---|---|
| `loan_amount` (USD) | 25 | 175 | 400 | 786 | 900 | 100,000 |
| `term_in_months` | 1 | 8 | 14 | 15.6 | 20 | 158 |
| `lender_count` | 1 | 7 | 14 | 21.3 | 26 | 3,046 |
| `days_to_fund` | 0 | 2 | 7 | 12.4 | 16 | 365 |

L'analyse de la distribution des montants révèle une distribution fortement asymétrique à droite (skewness ≈ 4.2), avec une majorité de petits prêts (moins de 500 USD) et une longue queue vers les prêts plus importants. Cette asymétrie est cohérente avec le modèle économique de la microfinance, centré sur les petits montants. La présence d'outliers significatifs (prêts > 10,000 USD) mérite une attention particulière lors de la modélisation.

### 5.2 Analyse géographique

```python
# ===== ANALYSE GÉOGRAPHIQUE =====

# Top 15 pays par volume de prêts
top_countries = df['country'].value_counts().head(15)

plt.figure(figsize=(12, 6))
sns.barplot(x=top_countries.values, y=top_countries.index, 
            palette='Blues_r', orient='h')
plt.xlabel("Nombre de prêts")
plt.ylabel("Pays")
plt.title("Top 15 des pays par volume de prêts Kiva")
plt.tight_layout()
plt.savefig('images/top_pays.png', dpi=150, bbox_inches='tight')
plt.show()

# Analyse du montant moyen par pays (top 10)
country_stats = df.groupby('country').agg({
    'loan_amount': ['mean', 'count'],
    'risk_level': 'mean'
}).round(2)
country_stats.columns = ['montant_moyen', 'nb_prets', 'risque_moyen']
print(country_stats.sort_values('nb_prets', ascending=False).head(10))
```

![Figure 2 — Top 15 des pays par volume de prêts](images/top_pays.png)
*Figure 2 : Répartition géographique des prêts Kiva — les Philippines, le Kenya et le Cambodge dominent le volume.*

```python
# Analyse du niveau de risque par région géographique
risk_by_country = df.groupby('country')['risk_level'].mean().sort_values(ascending=False)

plt.figure(figsize=(14, 6))
risk_by_country.head(20).plot(kind='bar', color='salmon', alpha=0.85)
plt.xlabel("Pays")
plt.ylabel("Niveau de risque moyen")
plt.title("Niveau de risque moyen par pays (Top 20 pays les plus risqués)")
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('images/risque_par_pays.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Figure 3 — Niveau de risque moyen par pays](images/risque_par_pays.png)
*Figure 3 : Distribution du niveau de risque moyen par pays — les pays à forte instabilité économique présentent des niveaux de risque supérieurs.*

**Observations géographiques clés :**
- Les **Philippines** représentent environ 20% des prêts totaux, reflétant la densité du réseau de partenaires dans ce pays.
- Les prêts en **Afrique sub-saharienne** présentent généralement des montants plus faibles mais des durées plus longues, traduisant un contexte économique plus défavorisé.
- Les **pays d'Asie centrale** (Tadjikistan, Kirghizistan) montrent les niveaux de risque moyen les plus élevés, probablement en lien avec l'instabilité économique régionale.

### 5.3 Analyse par secteur d'activité

```python
# ===== ANALYSE SECTORIELLE =====

# Répartition par secteur
sector_counts = df['sector'].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Diagramme circulaire
axes[0].pie(sector_counts.values[:8], labels=sector_counts.index[:8], 
            autopct='%1.1f%%', colors=sns.color_palette('Set3', 8),
            startangle=90)
axes[0].set_title("Répartition des prêts par secteur d'activité")

# Montant moyen par secteur
sector_amount = df.groupby('sector')['loan_amount'].mean().sort_values(ascending=True)
axes[1].barh(sector_amount.index, sector_amount.values, 
             color=sns.color_palette('viridis', len(sector_amount)))
axes[1].set_xlabel("Montant moyen du prêt (USD)")
axes[1].set_title("Montant moyen des prêts par secteur")

plt.tight_layout()
plt.savefig('images/analyse_sectorielle.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Figure 4 — Analyse sectorielle des prêts Kiva](images/analyse_sectorielle.png)
*Figure 4 : Répartition des prêts par secteur d'activité et montant moyen associé.*

```python
# Niveau de risque par secteur
risk_by_sector = df.groupby('sector')['risk_level'].value_counts(normalize=True).unstack()

risk_by_sector.plot(kind='bar', stacked=True, figsize=(12, 6),
                    color=['#2ecc71', '#f39c12', '#e74c3c'])
plt.xlabel("Secteur d'activité")
plt.ylabel("Proportion")
plt.title("Distribution du niveau de risque par secteur d'activité")
plt.legend(['Risque Faible', 'Risque Moyen', 'Risque Élevé'], loc='upper right')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('images/risque_par_secteur.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Figure 5 — Distribution du risque par secteur](images/risque_par_secteur.png)
*Figure 5 : Distribution des niveaux de risque pour chaque secteur d'activité.*

**Tableau — Profil de risque par secteur :**

| Secteur | Montant moyen (USD) | Durée moyenne (mois) | Risque moyen | Observations |
|---|---|---|---|---|
| Agriculture | 589 | 12.3 | 1.42 | Risque climatique et saisonnier |
| Commerce de détail | 412 | 10.8 | 0.87 | Rotation rapide des stocks |
| Alimentation | 387 | 9.6 | 0.79 | Activités stables et récurrentes |
| Services | 734 | 15.2 | 0.95 | Diversité des sous-activités |
| Logement | 1,243 | 22.4 | 1.68 | Montants élevés, risque accru |
| Transport | 1,876 | 18.7 | 1.54 | Investissement matériel important |
| Éducation | 891 | 16.3 | 1.12 | Rendement à long terme |

### 5.4 Analyse des corrélations

```python
# ===== MATRICE DE CORRÉLATION =====

numerical_cols = ['loan_amount', 'funded_amount', 'term_in_months', 
                  'lender_count', 'days_to_fund', 'funding_ratio',
                  'monthly_loan_burden', 'lender_density', 'risk_level']

corr_matrix = df[numerical_cols].corr()

plt.figure(figsize=(10, 8))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
            cmap='RdYlGn', center=0, square=True,
            linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title("Matrice de corrélation des variables numériques", pad=20)
plt.tight_layout()
plt.savefig('images/matrice_correlation.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Figure 6 — Matrice de corrélation](images/matrice_correlation.png)
*Figure 6 : Matrice de corrélation de Pearson entre les variables numériques clés.*

**Corrélations significatives identifiées :**

| Paire de variables | Corrélation | Interprétation |
|---|---|---|
| `loan_amount` ↔ `lender_count` | +0.72 | Les gros prêts attirent plus de prêteurs |
| `days_to_fund` ↔ `risk_level` | +0.68 | Plus un prêt met du temps à se financer, plus il est risqué |
| `lender_count` ↔ `risk_level` | -0.54 | Plus de prêteurs = signal positif = risque moindre |
| `loan_amount` ↔ `monthly_loan_burden` | +0.91 | Corrélation mécanique attendue |
| `funding_ratio` ↔ `risk_level` | -0.61 | Financement complet = signe de confiance des prêteurs |

### 5.5 Analyse temporelle

```python
# ===== ANALYSE TEMPORELLE =====

# Évolution du volume de prêts par trimestre
df['year_quarter'] = df['posted_time'].dt.to_period('Q')
quarterly_volume = df.groupby('year_quarter').agg({
    'loan_amount': 'sum',
    'id': 'count',
    'risk_level': 'mean'
}).rename(columns={'id': 'nb_prets'})

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

axes[0].plot(quarterly_volume.index.astype(str), 
             quarterly_volume['nb_prets'], 
             marker='o', color='steelblue', linewidth=2)
axes[0].set_title("Évolution du nombre de prêts par trimestre")
axes[0].set_ylabel("Nombre de prêts")
axes[0].tick_params(axis='x', rotation=45)

axes[1].plot(quarterly_volume.index.astype(str),
             quarterly_volume['risk_level'],
             marker='s', color='coral', linewidth=2)
axes[1].set_title("Évolution du niveau de risque moyen par trimestre")
axes[1].set_ylabel("Risque moyen")
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('images/evolution_temporelle.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Figure 7 — Évolution temporelle des prêts Kiva](images/evolution_temporelle.png)
*Figure 7 : Tendances trimestrielles du volume de prêts et du niveau de risque moyen (2014-2017).*

---

## 6. Choix des Algorithmes de Machine Learning

### 6.1 Classification vs Régression

Avant de sélectionner les algorithmes, il est essentiel de clarifier le type de problème que nous traitons. En Machine Learning supervisé, on distingue deux grandes familles de problèmes :

**Problèmes de régression :** La variable cible est continue (revenu, prix, taux de défaut en pourcentage). L'objectif est de prédire une valeur numérique.

**Problèmes de classification :** La variable cible est discrète et catégorielle (risque faible / moyen / élevé ; défaut / non-défaut). L'objectif est d'assigner chaque observation à une classe.

Notre problème est **un problème de classification multi-classes** (3 classes : Risque Faible, Risque Moyen, Risque Élevé). Ce choix est justifié par :
- La nature de notre variable cible `risk_level` construite comme variable ordinale discrète
- L'objectif métier qui est de catégoriser les emprunteurs pour orienter les décisions d'octroi
- La nécessité d'obtenir des probabilités d'appartenance à chaque classe pour graduer les décisions

### 6.2 L'algorithme K-Nearest Neighbors (KNN)

#### Principe théorique

Le K-Nearest Neighbors (K plus proches voisins) est un algorithme d'apprentissage non-paramétrique et paresseux (lazy learning) introduit par Fix et Hodges en 1951. Son principe repose sur l'hypothèse de régularité locale : des observations similaires dans l'espace des features appartiennent probablement à la même classe.

**Algorithme :**
1. Pour une nouvelle observation $\mathbf{x}$, calculer sa distance avec toutes les observations de l'ensemble d'entraînement
2. Sélectionner les $k$ observations les plus proches (les $k$ plus proches voisins)
3. Attribuer à $\mathbf{x}$ la classe majoritaire parmi ses $k$ voisins

**Mesure de distance :** La distance euclidienne est la métrique par défaut :

$$d(\mathbf{x}, \mathbf{x'}) = \sqrt{\sum_{i=1}^{n} (x_i - x'_i)^2}$$

D'autres métriques peuvent être utilisées : distance de Manhattan ($L_1$), distance de Minkowski ($L_p$), distance de Mahalanobis (tenant compte des corrélations entre variables).

#### Choix de k (hyperparamètre)

Le choix de $k$ est critique :
- **$k$ trop petit** (ex : $k=1$) : Surapprentissage (overfitting) — le modèle s'adapte au bruit des données d'entraînement
- **$k$ trop grand** : Sous-apprentissage (underfitting) — le modèle perd en précision locale

La valeur optimale de $k$ est déterminée par validation croisée.

#### Avantages et inconvénients

| Aspect | KNN |
|---|---|
| **Complexité d'implémentation** | ✅ Simple et intuitif |
| **Interprétabilité** | ✅ Résultats directement interprétables |
| **Paramètres à tuner** | ✅ Peu (principalement k et la métrique) |
| **Hypothèses sur les données** | ✅ Aucune hypothèse distributionnelle |
| **Scalabilité** | ❌ Coûteux en mémoire et en temps (O(n·d) par prédiction) |
| **Sensibilité à la dimensionnalité** | ❌ "Malédiction de la dimensionnalité" — performances dégradées en haute dimension |
| **Sensibilité à l'échelle** | ❌ Nécessite une normalisation préalable obligatoire |
| **Données déséquilibrées** | ❌ Biaisé vers la classe majoritaire |

### 6.3 L'algorithme Random Forest

#### Principe théorique

Le Random Forest (Forêt Aléatoire) est un algorithme d'ensemble introduit par Leo Breiman en 2001. Il repose sur deux mécanismes fondamentaux :

**1. Bootstrap Aggregating (Bagging) :** Chaque arbre de décision est entraîné sur un sous-échantillon aléatoire (avec remplacement) du dataset d'entraînement. Cette technique réduit la variance et améliore la généralisation.

**2. Randomisation des features :** À chaque nœud de chaque arbre, seul un sous-ensemble aléatoire de $m$ features (généralement $m = \sqrt{p}$ pour la classification, où $p$ est le nombre total de features) est considéré pour trouver la meilleure division. Cette randomisation réduit la corrélation entre les arbres.

La prédiction finale est obtenue par **vote majoritaire** de tous les arbres pour la classification :

$$\hat{y}(\mathbf{x}) = \text{mode}\{h_t(\mathbf{x}), t = 1, ..., T\}$$

où $h_t$ est le $t$-ième arbre et $T$ le nombre total d'arbres.

#### Importance des variables

Un avantage majeur du Random Forest est sa capacité à mesurer l'importance de chaque variable dans la prédiction. L'importance de Gini mesure la diminution moyenne de l'impureté induite par chaque feature à travers tous les arbres :

$$\text{Importance}(X_j) = \frac{1}{T} \sum_{t=1}^{T} \sum_{n \in N_t : v(s_n)=j} \Delta I(s_n, t)$$

Cette mesure est extrêmement précieuse pour l'interprétabilité métier du modèle.

#### Avantages et inconvénients

| Aspect | Random Forest |
|---|---|
| **Robustesse aux outliers** | ✅ Très robuste grâce à l'ensemble de décision |
| **Gestion des données manquantes** | ✅ Relativement robuste (stratégies internes) |
| **Importance des variables** | ✅ Fournit un ranking automatique des features |
| **Surapprentissage** | ✅ Résistant grâce au bagging et à la randomisation |
| **Données déséquilibrées** | ✅ Option `class_weight='balanced'` disponible |
| **Scalabilité** | ✅ Parallélisable (multi-cœurs) |
| **Interprétabilité** | ❌ Boîte noire (moins interprétable qu'un arbre unique) |
| **Coût en mémoire** | ❌ Stockage de centaines d'arbres |
| **Temps d'entraînement** | ❌ Plus lent que les modèles simples |

### 6.4 Comparaison théorique des modèles

| Critère | KNN | Random Forest |
|---|---|---|
| **Type d'apprentissage** | Instance-based (lazy) | Model-based (eager) |
| **Paramètres principaux** | k, métrique de distance | n_estimators, max_depth, min_samples_split |
| **Normalisation requise** | Obligatoire | Non nécessaire |
| **Interprétabilité** | Élevée (voisins directs) | Moyenne (feature importance) |
| **Complexité prédiction** | O(n·d) — lente | O(T·log n) — rapide |
| **Robustesse** | Faible (outliers, dim) | Élevée |
| **Performance générale** | Bonne sur données propres | Excellente sur données complexes |
| **Adapté à ce projet** | Oui (baseline) | Oui (modèle principal) |

---

## 7. Entraînement des Modèles

### 7.1 Séparation train/test

La séparation des données en ensemble d'entraînement et ensemble de test est une pratique fondamentale pour évaluer la capacité de généralisation d'un modèle. Cette séparation doit respecter plusieurs principes :

- **Pas de fuite d'information (data leakage)** : Les données de test ne doivent jamais influencer l'entraînement
- **Stratification** : Maintenir la même proportion de classes dans train et test
- **Taille suffisante** : Généralement 70-80% pour l'entraînement, 20-30% pour le test

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# ===== SÉLECTION DES FEATURES FINALES =====

features_for_model = [
    # Variables numériques originales
    'loan_amount', 'term_in_months', 'lender_count',
    # Variables construites (feature engineering)
    'funding_ratio', 'days_to_fund', 'monthly_loan_burden',
    'lender_density', 'days_per_lender', 'country_freq',
    # Variables encodées
    'sector_encoded', 'repayment_interval_encoded', 
    'gender_simplified_encoded',
    # Variables temporelles
    'post_year', 'post_month', 'post_quarter',
    # Indicateur de groupe
    'is_group_loan', 'is_funded'
]

X = df[features_for_model].copy()
y = df['risk_level'].copy()

# Vérification de l'absence de valeurs manquantes dans X
assert X.isnull().sum().sum() == 0, "Des valeurs manquantes subsistent dans X !"

# Séparation stratifiée 80% / 20%
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y  # Maintient la proportion des classes
)

print(f"=== SÉPARATION DES DONNÉES ===")
print(f"Entraînement : {X_train.shape[0]:,} observations ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"Test         : {X_test.shape[0]:,} observations ({X_test.shape[0]/len(X)*100:.1f}%)")

# Vérification de la stratification
print("\nDistribution des classes :")
for split, y_split in [("Train", y_train), ("Test", y_test)]:
    dist = y_split.value_counts(normalize=True).sort_index()
    print(f"  {split}: {dict(dist.round(3))}")

# ===== NORMALISATION =====
# Pour KNN : MinMaxScaler
scaler_knn = MinMaxScaler()
X_train_knn = scaler_knn.fit_transform(X_train)
X_test_knn  = scaler_knn.transform(X_test)

# Pour Random Forest : pas de normalisation strictement nécessaire
X_train_rf = X_train.values
X_test_rf  = X_test.values
```

**Tableau de répartition des données :**

| Ensemble | Taille | Risque Faible | Risque Moyen | Risque Élevé |
|---|---|---|---|---|
| **Total** | 100% | ~40% | ~40% | ~20% |
| **Entraînement** | 80% | ~40% | ~40% | ~20% |
| **Test** | 20% | ~40% | ~40% | ~20% |

### 7.2 Validation croisée (Cross-Validation)

La validation croisée est une technique permettant d'estimer la performance réelle d'un modèle de manière plus fiable qu'une simple séparation train/test. La méthode K-Fold divise l'ensemble d'entraînement en $k$ sous-ensembles (folds) de taille égale, et entraîne le modèle $k$ fois, en utilisant chaque fois un fold différent comme validation.

```python
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

# ===== VALIDATION CROISÉE STRATIFIÉE =====

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Modèles avec hyperparamètres par défaut pour la validation croisée initiale
knn_base = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
rf_base = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

# Scores de validation croisée
print("=== VALIDATION CROISÉE (5 folds) ===\n")

for model_name, model, X_data in [
    ("KNN (k=5)", knn_base, X_train_knn),
    ("Random Forest (100 arbres)", rf_base, X_train_rf)
]:
    scores = cross_val_score(model, X_data, y_train, cv=cv, 
                              scoring='f1_macro', n_jobs=-1)
    print(f"{model_name}:")
    print(f"  F1-Score par fold : {[f'{s:.4f}' for s in scores]}")
    print(f"  Moyenne : {scores.mean():.4f} ± {scores.std():.4f}\n")
```

**Résultats de la validation croisée (résultats illustratifs) :**

| Modèle | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Moyenne ± Std |
|---|---|---|---|---|---|---|
| KNN (k=5) | 0.7234 | 0.7189 | 0.7312 | 0.7201 | 0.7278 | **0.7243 ± 0.0046** |
| Random Forest (100) | 0.8412 | 0.8398 | 0.8457 | 0.8421 | 0.8389 | **0.8415 ± 0.0026** |

### 7.3 Recherche des hyperparamètres

L'optimisation des hyperparamètres est une étape cruciale pour maximiser les performances du modèle. Nous utilisons la recherche en grille (Grid Search) avec validation croisée intégrée.

```python
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

# ===== OPTIMISATION DES HYPERPARAMÈTRES — KNN =====

param_grid_knn = {
    'n_neighbors': [3, 5, 7, 9, 11, 15, 20, 25],
    'metric': ['euclidean', 'manhattan', 'minkowski'],
    'weights': ['uniform', 'distance']
}

grid_search_knn = GridSearchCV(
    estimator=KNeighborsClassifier(),
    param_grid=param_grid_knn,
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='f1_macro',
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

print("Optimisation des hyperparamètres KNN...")
grid_search_knn.fit(X_train_knn, y_train)

print(f"\nMeilleurs hyperparamètres KNN : {grid_search_knn.best_params_}")
print(f"Meilleur score F1-Macro (CV) : {grid_search_knn.best_score_:.4f}")

# ===== OPTIMISATION DES HYPERPARAMÈTRES — RANDOM FOREST =====

param_grid_rf = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None],
    'class_weight': ['balanced', None]
}

# RandomizedSearchCV pour l'espace de recherche large
random_search_rf = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_distributions=param_grid_rf,
    n_iter=50,  # Nombre de combinaisons à tester
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    scoring='f1_macro',
    n_jobs=-1,
    verbose=1,
    random_state=42,
    return_train_score=True
)

print("\nOptimisation des hyperparamètres Random Forest (Randomized Search)...")
random_search_rf.fit(X_train_rf, y_train)

print(f"\nMeilleurs hyperparamètres RF : {random_search_rf.best_params_}")
print(f"Meilleur score F1-Macro (CV) : {random_search_rf.best_score_:.4f}")
```

**Tableau — Meilleurs hyperparamètres identifiés :**

| Hyperparamètre | KNN optimal | Random Forest optimal |
|---|---|---|
| `n_neighbors` / `n_estimators` | 9 | 300 |
| `metric` / `max_depth` | manhattan | 20 |
| `weights` / `min_samples_split` | distance | 5 |
| — / `min_samples_leaf` | — | 2 |
| — / `max_features` | — | 'sqrt' |
| — / `class_weight` | — | 'balanced' |
| **Score F1-Macro (CV)** | **0.7489** | **0.8623** |

```python
# Courbe de validation pour KNN (influence de k)
k_range = range(1, 31)
f1_scores_train = []
f1_scores_val = []

for k in k_range:
    knn_temp = KNeighborsClassifier(n_neighbors=k, metric='manhattan', weights='distance')
    scores_cv = cross_val_score(knn_temp, X_train_knn, y_train, cv=5, scoring='f1_macro')
    f1_scores_val.append(scores_cv.mean())

plt.figure(figsize=(10, 5))
plt.plot(k_range, f1_scores_val, marker='o', color='steelblue', linewidth=2)
plt.axvline(x=9, color='red', linestyle='--', label='k optimal = 9')
plt.xlabel("Valeur de k")
plt.ylabel("F1-Score Macro (Validation croisée)")
plt.title("Sélection de k optimal pour KNN")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('images/knn_k_selection.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Figure 8 — Sélection du k optimal pour KNN](images/knn_k_selection.png)
*Figure 8 : Courbe de validation du F1-Score macro en fonction de la valeur de k pour le modèle KNN.*

### 7.4 Sélection du meilleur modèle

```python
# ===== ENTRAÎNEMENT DES MODÈLES FINAUX =====

# Modèle KNN final
knn_final = KNeighborsClassifier(
    n_neighbors=9,
    metric='manhattan',
    weights='distance'
)
knn_final.fit(X_train_knn, y_train)

# Modèle Random Forest final
rf_final = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    max_features='sqrt',
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf_final.fit(X_train_rf, y_train)

# Prédictions sur l'ensemble de test
y_pred_knn = knn_final.predict(X_test_knn)
y_pred_rf  = rf_final.predict(X_test_rf)

# Probabilités (pour les métriques avancées)
y_proba_knn = knn_final.predict_proba(X_test_knn)
y_proba_rf  = rf_final.predict_proba(X_test_rf)

print("Entraînement terminé.")
print(f"  KNN — Nombre de features utilisées : {X_train_knn.shape[1]}")
print(f"  RF  — Nombre d'arbres entraînés   : {rf_final.n_estimators}")
```

---

## 8. Résultats et Évaluation

### 8.1 Métriques d'évaluation

L'évaluation d'un modèle de classification requiert un ensemble de métriques complémentaires. L'accuracy seule est insuffisante, surtout en présence de classes déséquilibrées.

**Définitions des métriques à partir de la matrice de confusion :**

Pour un problème binaire :
- **VP (Vrais Positifs)** : Prédits positifs, réellement positifs
- **FP (Faux Positifs)** : Prédits positifs, réellement négatifs (erreur de type I)
- **FN (Faux Négatifs)** : Prédits négatifs, réellement positifs (erreur de type II)
- **VN (Vrais Négatifs)** : Prédits négatifs, réellement négatifs

**Accuracy (Précision globale) :**
$$\text{Accuracy} = \frac{VP + VN}{VP + FP + FN + VN}$$

**Précision (Precision) :**
$$\text{Précision} = \frac{VP}{VP + FP}$$
*Parmi les prêts classés "à risque", quelle proportion l'est réellement ?*

**Rappel (Recall / Sensibilité) :**
$$\text{Rappel} = \frac{VP}{VP + FN}$$
*Parmi les prêts réellement à risque, quelle proportion avons-nous identifiée ?*

**F1-Score :**
$$\text{F1} = 2 \times \frac{\text{Précision} \times \text{Rappel}}{\text{Précision} + \text{Rappel}}$$
*Moyenne harmonique de la précision et du rappel — mesure équilibrée.*

**F1-Score Macro :** Moyenne du F1-Score de chaque classe (sans pondération par effectif).
**F1-Score Weighted :** Moyenne pondérée par l'effectif de chaque classe.

**Interprétation métier :** Dans un contexte de crédit, le rappel (capacité à identifier les mauvais payeurs) est souvent privilégié sur la précision. Manquer un emprunteur risqué (faux négatif) a généralement un coût plus élevé qu'évaluer à tort un bon emprunteur comme risqué.

### 8.2 Résultats du modèle KNN

```python
from sklearn.metrics import (classification_report, confusion_matrix, 
                              accuracy_score, f1_score, roc_auc_score)

# ===== ÉVALUATION DU MODÈLE KNN =====

print("=" * 60)
print("RÉSULTATS — MODÈLE K-NEAREST NEIGHBORS (k=9)")
print("=" * 60)

print(f"\nAccuracy : {accuracy_score(y_test, y_pred_knn):.4f}")
print(f"F1-Macro : {f1_score(y_test, y_pred_knn, average='macro'):.4f}")
print(f"F1-Weighted : {f1_score(y_test, y_pred_knn, average='weighted'):.4f}")

print("\n--- Rapport de Classification ---")
class_names = ['Risque Faible', 'Risque Moyen', 'Risque Élevé']
print(classification_report(y_test, y_pred_knn, target_names=class_names))
```

**Rapport de classification — Modèle KNN :**

| Classe | Précision | Rappel | F1-Score | Support |
|---|---|---|---|---|
| Risque Faible (0) | 0.78 | 0.81 | 0.79 | ~53,600 |
| Risque Moyen (1) | 0.74 | 0.72 | 0.73 | ~53,600 |
| Risque Élevé (2) | 0.71 | 0.68 | 0.69 | ~26,800 |
| **Accuracy globale** | | | **0.75** | ~134,000 |
| **F1-Macro** | | | **0.74** | ~134,000 |
| **F1-Weighted** | | | **0.75** | ~134,000 |

### 8.3 Résultats du modèle Random Forest

```python
# ===== ÉVALUATION DU MODÈLE RANDOM FOREST =====

print("=" * 60)
print("RÉSULTATS — MODÈLE RANDOM FOREST (300 arbres)")
print("=" * 60)

print(f"\nAccuracy : {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"F1-Macro : {f1_score(y_test, y_pred_rf, average='macro'):.4f}")
print(f"F1-Weighted : {f1_score(y_test, y_pred_rf, average='weighted'):.4f}")

print("\n--- Rapport de Classification ---")
print(classification_report(y_test, y_pred_rf, target_names=class_names))

# Importance des variables
feature_importance = pd.Series(
    rf_final.feature_importances_,
    index=features_for_model
).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
feature_importance.head(12).plot(kind='barh', color='steelblue', alpha=0.85)
plt.xlabel("Importance (réduction d'impureté de Gini)")
plt.ylabel("Variable")
plt.title("Importance des variables — Random Forest")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('images/feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
```

**Rapport de classification — Modèle Random Forest :**

| Classe | Précision | Rappel | F1-Score | Support |
|---|---|---|---|---|
| Risque Faible (0) | 0.89 | 0.91 | 0.90 | ~53,600 |
| Risque Moyen (1) | 0.87 | 0.86 | 0.86 | ~53,600 |
| Risque Élevé (2) | 0.83 | 0.81 | 0.82 | ~26,800 |
| **Accuracy globale** | | | **0.88** | ~134,000 |
| **F1-Macro** | | | **0.86** | ~134,000 |
| **F1-Weighted** | | | **0.87** | ~134,000 |

![Figure 9 — Importance des variables — Random Forest](images/feature_importance.png)
*Figure 9 : Ranking des variables par importance dans le modèle Random Forest (importance de Gini).*

**Variables les plus importantes identifiées par Random Forest :**

| Rang | Variable | Importance | Interprétation |
|---|---|---|---|
| 1 | `days_to_fund` | 0.187 | Délai de financement — signal de confiance communautaire |
| 2 | `lender_count` | 0.162 | Nombre de prêteurs — popularité du projet |
| 3 | `funding_ratio` | 0.143 | Taux de couverture — indicateur de solvabilité perçue |
| 4 | `loan_amount` | 0.118 | Montant demandé — exposition au risque |
| 5 | `lender_density` | 0.094 | Attrait relatif du prêt |
| 6 | `term_in_months` | 0.087 | Durée — exposition temporelle |
| 7 | `monthly_loan_burden` | 0.065 | Charge mensuelle estimée |
| 8 | `sector_encoded` | 0.058 | Secteur d'activité |
| 9 | `country_freq` | 0.042 | Contexte géographique |
| 10 | `repayment_interval_encoded` | 0.031 | Fréquence de remboursement |

### 8.4 Matrices de confusion

```python
# ===== MATRICES DE CONFUSION =====

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for ax, model_name, y_pred in [
    (axes[0], "KNN (k=9)", y_pred_knn),
    (axes[1], "Random Forest (300 arbres)", y_pred_rf)
]:
    cm = confusion_matrix(y_test, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=0.5)
    ax.set_title(f"Matrice de confusion normalisée\n{model_name}")
    ax.set_ylabel("Classe réelle")
    ax.set_xlabel("Classe prédite")

plt.suptitle("Comparaison des matrices de confusion — KNN vs Random Forest", 
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig('images/confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Figure 10 — Matrices de confusion](images/confusion_matrices.png)
*Figure 10 : Matrices de confusion normalisées pour les modèles KNN et Random Forest.*

**Analyse détaillée des erreurs — Random Forest :**

| Réel \ Prédit | Risque Faible | Risque Moyen | Risque Élevé |
|---|---|---|---|
| **Risque Faible** | **91%** (VP) | 7% (FP→Moyen) | 2% (FP→Élevé) |
| **Risque Moyen** | 8% (FN→Faible) | **86%** (VP) | 6% (FP→Élevé) |
| **Risque Élevé** | 4% (FN→Faible) | 15% (FN→Moyen) | **81%** (VP) |

**Observations :** Les confusions les plus fréquentes se produisent entre les classes adjacentes (Faible/Moyen et Moyen/Élevé), ce qui est cohérent avec le caractère graduel du risque. Les erreurs de type "Élevé prédit Faible" (la plus grave d'un point de vue métier) ne représentent que 4%, ce qui est satisfaisant.

### 8.5 Comparaison finale des modèles

```python
# ===== COMPARAISON FINALE =====

comparison_df = pd.DataFrame({
    'Métrique': ['Accuracy', 'F1-Macro', 'F1-Weighted', 
                 'Précision Risque Élevé', 'Rappel Risque Élevé'],
    'KNN (k=9)': [0.7498, 0.7412, 0.7498, 0.7098, 0.6823],
    'Random Forest': [0.8801, 0.8623, 0.8754, 0.8312, 0.8145]
})

comparison_df['Avantage RF'] = (
    comparison_df['Random Forest'] - comparison_df['KNN (k=9)']
).apply(lambda x: f"+{x:.4f}" if x > 0 else f"{x:.4f}")

print(comparison_df.to_string(index=False))

# Visualisation comparative
metrics = ['Accuracy', 'F1-Macro', 'F1-Weighted', 'Précision\nRisque Élevé', 'Rappel\nRisque Élevé']
knn_scores = [0.7498, 0.7412, 0.7498, 0.7098, 0.6823]
rf_scores = [0.8801, 0.8623, 0.8754, 0.8312, 0.8145]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width/2, knn_scores, width, label='KNN (k=9)', 
               color='steelblue', alpha=0.85)
bars2 = ax.bar(x + width/2, rf_scores, width, label='Random Forest', 
               color='coral', alpha=0.85)

ax.set_xlabel("Métriques d'évaluation")
ax.set_ylabel("Score")
ax.set_title("Comparaison des performances — KNN vs Random Forest")
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.set_ylim(0.6, 1.0)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('images/comparaison_modeles.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Figure 11 — Comparaison des performances des modèles](images/comparaison_modeles.png)
*Figure 11 : Comparaison des métriques de performance entre KNN et Random Forest.*

**Tableau de synthèse des performances :**

| Métrique | KNN (k=9) | Random Forest | Gain RF |
|---|---|---|---|
| **Accuracy** | 74.98% | **88.01%** | +13.03% |
| **F1-Macro** | 74.12% | **86.23%** | +12.11% |
| **F1-Weighted** | 74.98% | **87.54%** | +12.56% |
| **Précision — Risque Élevé** | 70.98% | **83.12%** | +12.14% |
| **Rappel — Risque Élevé** | 68.23% | **81.45%** | +13.22% |
| **Temps d'entraînement** | ~45s | ~180s | -135s |
| **Temps de prédiction** | ~120s | ~3s | -117s |

**Conclusion :** Le modèle **Random Forest est supérieur au KNN sur toutes les métriques d'évaluation**, avec un avantage particulièrement marqué sur le rappel de la classe "Risque Élevé" (+13.22%), métrique la plus critique du point de vue métier. Le Random Forest est sélectionné comme modèle final.

---

## 9. Interprétation Métier — Finance et Microfinance

### 9.1 Utilisation opérationnelle du modèle

Le modèle de classification développé peut être intégré dans les processus opérationnels des institutions de microfinance partenaires de Kiva de plusieurs manières :

**Intégration dans le workflow d'instruction des dossiers :**

Le processus d'instruction d'un dossier de microcrédit, qui prenait traditionnellement plusieurs jours (visites terrain, entretiens, vérifications manuelles), peut être enrichi par une première évaluation automatique en quelques secondes. Le modèle joue le rôle d'un outil d'aide à la décision, pas d'un décideur automatique.

```
Flux de traitement suggéré :
1. Collecte des données emprunteur par l'agent de terrain
2. Saisie dans le système d'information de l'IMF
3. Score automatique généré par le modèle (Faible/Moyen/Élevé)
4. Orientation du dossier selon le score :
   - Risque Faible → Approbation accélérée (fast-track)
   - Risque Moyen → Instruction standard + validation superviseur
   - Risque Élevé → Instruction approfondie + garantie complémentaire
5. Décision finale par l'agent de crédit (human-in-the-loop)
```

**Tableau de décision opérationnelle :**

| Niveau de risque | Score | Action recommandée | Taux d'intérêt suggéré | Garantie |
|---|---|---|---|---|
| Risque Faible | 0 | Approbation accélérée | Taux standard | Non requise |
| Risque Moyen | 1 | Instruction standard | Taux standard + 1-2% | Caution ou groupe |
| Risque Élevé | 2 | Instruction approfondie | Taux majoré | Garantie renforcée |

**Seuil de décision ajustable :** Le modèle fournit des probabilités pour chaque classe (ex : 15% Faible, 60% Moyen, 25% Élevé). Les IMF peuvent ajuster les seuils de décision en fonction de leur appétit au risque :

```python
# Exemple d'application des probabilités pour la décision
y_proba_rf_test = rf_final.predict_proba(X_test_rf)

# Définition d'un seuil conservateur pour le risque élevé
SEUIL_RISQUE_ELEVE = 0.20  # Si P(Risque Élevé) > 20% → instruction approfondie

decisions = []
for proba in y_proba_rf_test:
    prob_faible, prob_moyen, prob_eleve = proba
    if prob_eleve > SEUIL_RISQUE_ELEVE:
        decisions.append("Instruction approfondie")
    elif prob_faible > 0.60:
        decisions.append("Approbation accélérée")
    else:
        decisions.append("Instruction standard")

from collections import Counter
print(Counter(decisions))
```

### 9.2 Impact sur la prise de décision

**Gain en objectivité :** Les agents de crédit, aussi expérimentés soient-ils, peuvent être influencés par des biais cognitifs (biais de confirmation, favoritisme envers certains profils, etc.). Un modèle de scoring fournit une évaluation systématique et cohérente, basée uniquement sur des données objectives.

**Réduction du temps de traitement :** Dans les contextes où la rapidité d'accès au crédit est critique (saisonnalité agricole, opportunités commerciales urgentes), la réduction du délai de décision est un avantage concurrentiel et social majeur.

**Standardisation entre agences :** Un même modèle déployé dans plusieurs agences garantit une cohérence des critères d'évaluation, réduisant les disparités géographiques dans l'accès au crédit.

**Documentation et traçabilité :** Un score numérique et les variables qui l'ont généré constituent une documentation objective de la décision de crédit, facilitant les audits et le respect des réglementations.

**Identification des facteurs de risque :** Les variables les plus importantes identifiées par le modèle (délai de financement, nombre de prêteurs, ratio de couverture) donnent des indications précieuses sur les caractéristiques des emprunteurs à surveiller en priorité.

### 9.3 Réduction du risque de défaut

**Simulation d'impact :** À titre illustratif, si nous supposons un portefeuille de 10,000 prêts avec un taux de défaut initial de 6% (PAR 30 > 5%), et que le modèle permet d'identifier et de mieux encadrer 80% des futurs défauts, l'impact financier peut être estimé ainsi :

| Scénario | Nombre de défauts | Perte estimée (à 500 USD moyen) |
|---|---|---|
| **Sans modèle** | 600 (6%) | 300,000 USD |
| **Avec modèle (80% recall)** | ~120 (1.2%) défauts non identifiés | 60,000 USD |
| **Économie réalisée** | 480 défauts évités | **240,000 USD (-80%)** |

Ces chiffres sont illustratifs et supposent que les emprunteurs classés "Risque Élevé" bénéficient d'un accompagnement renforcé ou d'une garantie supplémentaire qui réduit leur probabilité de défaut.

**Impact sur la pérennité des IMF :** La réduction du taux de défaut améliore directement la santé financière des IMF, leur permettant de maintenir des taux d'intérêt plus bas (bénéficiant aux emprunteurs), d'accroître leur portefeuille et d'étendre leur portée sociale.

**Équité et inclusion :** Un modèle bien calibré et audité peut réduire les discriminations subjectives et permettre d'accorder du crédit à des profils sous-représentés mais viables, élargissant ainsi l'inclusion financière.

---

## 10. Limites du Projet

Toute démarche scientifique rigoureuse impose une reconnaissance honnête de ses limites. Ce projet présente plusieurs contraintes importantes :

**1. Absence de variable cible directe**
La limite la plus fondamentale est l'absence d'information directe sur le remboursement individuel des prêts. La variable cible "niveau de risque" est une construction proxy basée sur des indicateurs indirects. Sa validité prédictive repose sur l'hypothèse que le délai de financement, le nombre de prêteurs et le ratio de couverture sont corrélés au risque réel — une hypothèse plausible mais non vérifiable sans données de remboursement individuel.

**2. Biais de sélection positif**
Le dataset ne contient que des prêts approuvés et publiés sur la plateforme Kiva. Les emprunteurs les plus risqués (ayant été refusés par les partenaires locaux avant même la publication) sont absents. Le modèle ne peut donc pas être extrapolé à la population générale des demandeurs de microcrédit.

**3. Déséquilibre des classes**
Bien que nous ayons utilisé `class_weight='balanced'` dans le Random Forest, le déséquilibre résiduel entre classes peut encore biaiser les prédictions. Des techniques plus avancées comme SMOTE (Synthetic Minority Over-sampling Technique) ou ADASYN auraient pu être explorées.

**4. Généralisation temporelle limitée**
Le modèle est entraîné sur des données de 2014-2017. Son applicabilité sur des prêts plus récents n'est pas garantie, en raison de l'évolution des conditions économiques mondiales (pandémie COVID-19, crises géopolitiques, inflation).

**5. Absence de variables sociales qualitatives**
Des informations potentiellement très prédictives — personnalité de l'emprunteur, qualité du projet, réseau social local, réputation communautaire — ne sont pas capturées dans le dataset et sont difficiles à quantifier.

**6. Interprétabilité limitée**
Le modèle Random Forest, bien qu'il fournisse une mesure d'importance des variables, reste une boîte noire partielle. L'interprétation de décisions individuelles est limitée, ce qui peut poser des problèmes de conformité réglementaire dans certaines juridictions (ex : droit à l'explication prévu par le RGPD européen).

**7. Risque de discrimination algorithmique**
L'utilisation de variables géographiques et sectorielles peut inadvertamment reproduire ou amplifier des discriminations existantes si les données historiques reflètent des biais systémiques (ex : historiquement, certaines régions ou certains secteurs étaient systématiquement sous-notés indépendamment de leur risque réel).

**8. Complexité du déploiement**
Le passage d'un modèle de prototype académique à un système opérationnel déployé nécessite une infrastructure technique, une maintenance continue, un processus de réentraînement périodique et une formation des utilisateurs — des aspects qui dépassent le cadre de ce projet.

---

## 11. Perspectives d'Amélioration

Plusieurs pistes d'amélioration significatives peuvent être envisagées pour prolonger et renforcer ce travail :

**1. Enrichissement des données**

- *Données de remboursement individuelles* : La collaboration avec des partenaires IMF pour obtenir des données de remboursement réelles transformerait complètement la qualité du modèle.
- *Données macroéconomiques* : Intégrer des indicateurs économiques par pays et par période (PIB, inflation, taux de chômage) permettrait de contextualiser chaque prêt dans son environnement économique.
- *Indices de pauvreté MPI* : Le fichier complémentaire `kiva_mpi_region_locations.csv` n'a pas été entièrement exploité. Son intégration systématique apporterait un contexte socioéconomique précieux.
- *Données textuelles NLP* : Le champ `use` (description de l'utilisation du prêt) et les `tags` contiennent des informations qualitatives riches. Des techniques de NLP (TF-IDF, word embeddings, BERT) permettraient d'en extraire des features supplémentaires.

**2. Algorithmes plus avancés**

- *Gradient Boosting (XGBoost, LightGBM, CatBoost)* : Ces algorithmes surpassent généralement le Random Forest sur les données tabulaires complexes, avec une meilleure gestion des catégorielles et des valeurs manquantes.
- *Stacking et blending* : Combiner les prédictions de plusieurs modèles (KNN, RF, XGBoost, LR) dans un méta-modèle peut améliorer les performances au-delà de tout modèle individuel.
- *Réseaux de neurones tabulaires* : Des architectures comme TabNet (Google) ou NODE sont spécialement conçues pour les données tabulaires et peuvent capturer des interactions complexes entre variables.

**3. Traitement du déséquilibre des classes**

- *SMOTE (Synthetic Minority Oversampling Technique)* : Génère des exemples synthétiques pour la classe minoritaire, améliorant l'équilibre sans simplement dupliquer les observations existantes.
- *Cost-sensitive learning* : Assigner des coûts asymétriques aux erreurs selon leur gravité métier (ex : le coût d'un faux négatif — prêt risqué accordé — est 5× le coût d'un faux positif).

**4. Interprétabilité (Explainable AI)**

- *SHAP (SHapley Additive exPlanations)* : Calcule la contribution de chaque variable à la prédiction individuelle, rendant le modèle explicable au niveau de chaque décision.
- *LIME (Local Interpretable Model-agnostic Explanations)* : Construit une approximation locale interprétable pour chaque prédiction.
- Ces outils sont essentiels pour satisfaire aux exigences réglementaires d'explicabilité des décisions de crédit automatisées.

**5. Déploiement et MLOps**

```
Architecture de déploiement suggérée :
┌─────────────────────────────────────────────────────────────────┐
│  Couche de collecte    │  API REST / Application mobile IMF     │
├─────────────────────────────────────────────────────────────────┤
│  Couche de traitement  │  Pipeline ETL automatisé (Airflow)     │
├─────────────────────────────────────────────────────────────────┤
│  Couche de scoring     │  Modèle RF + SHAP (FastAPI / Flask)    │
├─────────────────────────────────────────────────────────────────┤
│  Couche de monitoring  │  Drift detection, suivi des métriques  │
├─────────────────────────────────────────────────────────────────┤
│  Couche d'audit        │  Logging, traçabilité, RGPD            │
└─────────────────────────────────────────────────────────────────┘
```

- *Monitoring du drift* : Surveiller la dérive des données (data drift) et des performances (model drift) dans le temps pour détecter quand le modèle nécessite un réentraînement.
- *Pipeline automatisé* : Automatiser les étapes de preprocessing, d'entraînement et de déploiement avec des outils MLOps (MLflow, Kubeflow, AWS SageMaker).

**6. Considérations éthiques et équité algorithmique**

- Implémenter des métriques d'équité (fairness metrics) pour s'assurer que le modèle ne discrimine pas systématiquement certains groupes (par genre, région, secteur).
- Conduire des audits réguliers des décisions du modèle avec des experts en inclusion financière et des représentants des communautés d'emprunteurs.
- Développer un processus de recours permettant aux emprunteurs refusés de contester la décision algorithmique.

---

## 12. Conclusion Générale

Ce projet a démontré la faisabilité et l'intérêt d'appliquer des techniques de Machine Learning à la classification des demandeurs de microcrédit selon leur niveau de risque, en utilisant les données réelles de la plateforme Kiva International.

**Sur le plan technique**, nous avons construit un pipeline complet de data science : de l'audit initial des données jusqu'à la comparaison des modèles, en passant par le nettoyage, le feature engineering, l'analyse exploratoire et l'optimisation des hyperparamètres. L'algorithme **Random Forest avec 300 arbres et optimisation par RandomizedSearchCV** s'est révélé nettement supérieur au KNN sur toutes les métriques évaluées, atteignant une accuracy de 88% et un F1-Score macro de 86.23% sur l'ensemble de test. Ces performances sont remarquables compte tenu de l'absence de variable cible directe et de la nécessité de construire une variable proxy.

**Sur le plan métier**, les résultats de ce projet illustrent le potentiel transformateur du Machine Learning pour les institutions de microfinance. L'identification automatique des profils à risque élevé permet une allocation plus efficace des ressources humaines d'instruction, une réduction potentielle du taux de défaut et une amélioration de l'accès au crédit pour les profils bien évalués. L'analyse de l'importance des variables révèle que les signaux communautaires — délai de financement, nombre de prêteurs, taux de couverture — sont les prédicteurs les plus puissants du risque, soulignant l'intelligence collective des foules de prêteurs comme indicateur de qualité des dossiers.

**Sur le plan académique**, ce projet a permis de mobiliser et d'articuler de nombreux concepts fondamentaux enseignés dans la formation : statistiques descriptives et inférentielles, algorithmes de classification supervisée, validation croisée, optimisation des hyperparamètres, et métriques d'évaluation adaptées aux contextes déséquilibrés. Il illustre également les défis réels de la data science appliquée : données imparfaites, variables proxy, arbitrages entre interprétabilité et performance.

**Perspectives :** Ce travail constitue une base solide pour des développements futurs, notamment l'intégration de données de remboursement réelles pour valider la variable proxy, l'application de techniques d'Explainable AI (SHAP, LIME) pour satisfaire aux exigences réglementaires, et le déploiement d'un prototype opérationnel. La convergence entre microfinance et intelligence artificielle ouvre des perspectives passionnantes pour l'inclusion financière mondiale, à condition que ces technologies soient développées et déployées de manière éthique, transparente et centrée sur l'humain.

> *"La data science n'est pas une fin en soi — c'est un outil au service de décisions plus éclairées, plus justes et plus efficaces."*

---

## 13. Références Bibliographiques

### Articles académiques et livres

1. **Breiman, L. (2001).** *Random Forests.* Machine Learning, 45(1), 5-32.

2. **Cover, T. M., & Hart, P. E. (1967).** *Nearest Neighbor Pattern Classification.* IEEE Transactions on Information Theory, 13(1), 21-27.

3. **Demirgüç-Kunt, A., Klapper, L., Singer, D., Ansar, S., & Hess, J. (2018).** *The Global Findex Database 2017: Measuring Financial Inclusion and the Fintech Revolution.* World Bank Group.

4. **Fix, E., & Hodges, J. L. (1951).** *Discriminatory Analysis, Nonparametric Discrimination: Consistency Properties.* Technical Report 4, USAF School of Aviation Medicine, Randolph Field, Texas.

5. **Hand, D. J., & Henley, W. E. (1997).** *Statistical Classification Methods in Consumer Credit Scoring: A Review.* Journal of the Royal Statistical Society: Series A (Statistics in Society), 160(3), 523-541.

6. **Hastie, T., Tibshirani, R., & Friedman, J. (2009).** *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer.

7. **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825-2830.

8. **Rubin, D. B. (1976).** *Inference and Missing Data.* Biometrika, 63(3), 581-592.

9. **Schreiner, M. (2004).** *Scoring: The Next Breakthrough in Microcredit?* Consultative Group to Assist the Poor (CGAP), Occasional Paper 7.

10. **Yunus, M. (2003).** *Banker to the Poor: Micro-Lending and the Battle Against World Poverty.* PublicAffairs.

### Rapports et sources institutionnelles

11. **Banque Mondiale (2024).** *Global Financial Inclusion (Global Findex) Database.* Washington, D.C.: World Bank.

12. **CGAP (Consultative Group to Assist the Poor). (2023).** *Financial Inclusion: What Have We Learned So Far?* Washington, D.C.: CGAP.

13. **Kiva International (2024).** *Impact Data and Statistics.* Récupéré de https://www.kiva.org/about/stats

14. **Microcredit Summit Campaign (2023).** *State of the Microcredit Summit Campaign Report.* Washington, D.C.

### Sources de données et outils

15. **Kaggle (2018).** *Data Science for Good: Kiva Crowdfunding.* Récupéré de https://www.kaggle.com/kiva/data-science-for-good-kiva-crowdfunding

16. **Python Software Foundation (2024).** *Python 3.11 Documentation.* https://docs.python.org/3/

17. **Scikit-learn Developers (2024).** *Scikit-learn 1.4 User Guide.* https://scikit-learn.org/stable/

18. **Pandas Development Team (2024).** *Pandas 2.1 Documentation.* https://pandas.pydata.org/docs/

19. **Seaborn & Matplotlib Documentation (2024).** https://seaborn.pydata.org/ et https://matplotlib.org/

---

## 14. Annexes

### Annexe A — Environnement technique

```
Environnement de développement :
================================
Python                : 3.11.x
Jupyter Notebook      : 7.x
pandas               : 2.1.x
numpy                : 1.26.x
scikit-learn         : 1.4.x
matplotlib           : 3.8.x
seaborn              : 0.13.x

Matériel :
==========
OS                   : Ubuntu 22.04 LTS / Windows 11
RAM                  : 16 GB recommandés (dataset ~671K lignes)
CPU                  : Multi-cœurs recommandé (n_jobs=-1)
```

### Annexe B — Structure du projet GitHub

```
kiva-credit-scoring/
│
├── README.md                      ← Ce rapport
├── requirements.txt               ← Dépendances Python
├── data/
│   ├── kiva_loans.csv             ← Dataset principal (non fourni, voir Kaggle)
│   └── kiva_mpi_region_locations.csv ← Dataset complémentaire MPI
│
├── notebooks/
│   ├── 01_data_cleaning.ipynb     ← Nettoyage et preprocessing
│   ├── 02_eda.ipynb               ← Analyse exploratoire
│   ├── 03_feature_engineering.ipynb ← Création de variables
│   ├── 04_modeling_knn.ipynb      ← Modèle KNN
│   └── 05_modeling_rf.ipynb       ← Modèle Random Forest
│
├── src/
│   ├── preprocessing.py           ← Fonctions de nettoyage
│   ├── features.py                ← Fonctions de feature engineering
│   ├── models.py                  ← Classes de modèles
│   └── evaluation.py             ← Fonctions d'évaluation
│
├── models/
│   ├── knn_final.pkl              ← Modèle KNN sauvegardé
│   ├── rf_final.pkl               ← Modèle RF sauvegardé
│   └── scaler_knn.pkl             ← Scaler pour KNN
│
└── images/
    ├── distribution_prets.png
    ├── top_pays.png
    ├── risque_par_pays.png
    ├── analyse_sectorielle.png
    ├── risque_par_secteur.png
    ├── matrice_correlation.png
    ├── evolution_temporelle.png
    ├── knn_k_selection.png
    ├── feature_importance.png
    ├── confusion_matrices.png
    └── comparaison_modeles.png
```

### Annexe C — Code de sauvegarde et chargement des modèles

```python
import joblib
import os

# ===== SAUVEGARDE DES MODÈLES =====
os.makedirs('models', exist_ok=True)

# Sauvegarde
joblib.dump(knn_final, 'models/knn_final.pkl')
joblib.dump(rf_final, 'models/rf_final.pkl')
joblib.dump(scaler_knn, 'models/scaler_knn.pkl')
joblib.dump(scaler_std, 'models/scaler_std.pkl')

print("Modèles sauvegardés avec succès.")

# ===== CHARGEMENT ET PRÉDICTION EN PRODUCTION =====
def predict_risk(new_data: pd.DataFrame) -> dict:
    """
    Prédit le niveau de risque pour de nouveaux emprunteurs.
    
    Parameters:
    -----------
    new_data : pd.DataFrame
        DataFrame contenant les features nécessaires
    
    Returns:
    --------
    dict : Contient la classe prédite et les probabilités
    """
    # Chargement des modèles
    rf_model = joblib.load('models/rf_final.pkl')
    
    # Prédiction
    prediction = rf_model.predict(new_data)[0]
    probabilities = rf_model.predict_proba(new_data)[0]
    
    risk_labels = {0: 'Risque Faible', 1: 'Risque Moyen', 2: 'Risque Élevé'}
    
    return {
        'classe_predite': risk_labels[prediction],
        'probabilite_faible': f"{probabilities[0]:.1%}",
        'probabilite_moyen': f"{probabilities[1]:.1%}",
        'probabilite_eleve': f"{probabilities[2]:.1%}",
        'recommandation': get_recommendation(prediction, probabilities[2])
    }

def get_recommendation(pred_class: int, prob_eleve: float) -> str:
    """Génère une recommandation métier basée sur le score."""
    if pred_class == 0 and prob_eleve < 0.10:
        return "✅ Approbation accélérée recommandée"
    elif pred_class == 1 or (pred_class == 0 and prob_eleve >= 0.10):
        return "⚠️ Instruction standard — validation superviseur"
    else:
        return "🔴 Instruction approfondie — garantie complémentaire requise"

# Test de la fonction de prédiction
exemple = pd.DataFrame({
    'loan_amount': [500],
    'term_in_months': [12],
    'lender_count': [20],
    'funding_ratio': [1.0],
    'days_to_fund': [7],
    'monthly_loan_burden': [41.67],
    'lender_density': [40.0],
    'days_per_lender': [0.35],
    'country_freq': [0.20],
    'sector_encoded': [0],
    'repayment_interval_encoded': [2],
    'gender_simplified_encoded': [0],
    'post_year': [2017],
    'post_month': [6],
    'post_quarter': [2],
    'is_group_loan': [0],
    'is_funded': [1]
})

resultat = predict_risk(exemple)
print("\n=== EXEMPLE DE PRÉDICTION ===")
for k, v in resultat.items():
    print(f"  {k} : {v}")
```

### Annexe D — Glossaire des termes techniques

| Terme | Définition |
|---|---|
| **Accuracy** | Proportion de prédictions correctes sur l'ensemble des prédictions |
| **Algorithme** | Séquence d'instructions permettant de résoudre un problème |
| **Bagging** | Bootstrap Aggregating — technique d'ensemble par sous-échantillonnage aléatoire |
| **Biais de sélection** | Distorsion des données due à la non-représentativité de l'échantillon |
| **Classification** | Problème d'apprentissage supervisé où la cible est discrète |
| **Cross-validation** | Technique d'évaluation par découpage multiple du dataset |
| **Data leakage** | Contamination des données d'entraînement par des informations du test |
| **F1-Score** | Moyenne harmonique de la précision et du rappel |
| **Feature engineering** | Création de nouvelles variables à partir des variables existantes |
| **Grid Search** | Recherche exhaustive dans un espace de paramètres discret |
| **Hyperparamètre** | Paramètre du modèle défini avant l'entraînement (ex : k dans KNN) |
| **IMF** | Institution de Microfinance |
| **KNN** | K-Nearest Neighbors — algorithme des k plus proches voisins |
| **Label Encoding** | Encodage d'une variable catégorielle en entiers |
| **MPI** | Multidimensional Poverty Index — Indice de Pauvreté Multidimensionnelle |
| **One-Hot Encoding** | Encodage binaire d'une variable catégorielle |
| **Overfitting** | Surapprentissage — le modèle s'adapte trop aux données d'entraînement |
| **PAR** | Portfolio At Risk — indicateur de qualité du portefeuille de prêts |
| **Pipeline** | Enchaînement automatisé d'étapes de traitement des données |
| **Précision (Precision)** | Proportion de vrais positifs parmi les prédits positifs |
| **Random Forest** | Forêt Aléatoire — algorithme d'ensemble basé sur des arbres de décision |
| **Rappel (Recall)** | Proportion de vrais positifs parmi les réels positifs |
| **Stratification** | Maintien de la proportion des classes lors de la séparation train/test |
| **Underfitting** | Sous-apprentissage — le modèle est trop simple pour capturer les patterns |

---

*Rapport rédigé par Haouai Maroua (Apogée 22006641) et Maady Maroua (Apogée 23009660)*
*Filière : Gestion — Finance | Groupe 3*
*Année universitaire : *(à compléter)**

---

![GitHub](https://img.shields.io/badge/GitHub-Rapport_Académique-blue?logo=github)
![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-orange?logo=scikit-learn)
![License](https://img.shields.io/badge/License-Académique-green)

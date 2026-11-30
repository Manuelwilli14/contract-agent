# Contrats utilisés par le projet

Les noms de fichier des contrats CUAD sont identiques à la colonne `Filename`
de `data/cuad/CUAD_v1/master_clauses.csv`, ce qui permet de retrouver les
annotations de référence. Aucun contrat n'apparaît dans deux dossiers.

## `develop/` : 3 contrats CUAD pour mettre au point l'agent

| Contrat | Type | Catégories annotées |
|---|---|---|
| CreditcardscomInc | Affiliate | 10 |
| CybergyHoldingsInc | Affiliate | 16 |
| DigitalCinemaDestinationsCorp | Affiliate | 27 |

## `evaluation/` : 10 contrats CUAD réservés à l'évaluation

Ne pas les utiliser pendant le développement, pour garder une mesure honnête.

| Contrat | Type | Catégories annotées |
|---|---|---|
| 2ThemartComInc | Co-Branding | 20 |
| DeltathreeInc | Co-Branding | 10 |
| EbixInc | Co-Branding | 18 |
| EdietsComInc | Co-Branding | 22 |
| LinkPlusCorp | Affiliate | 14 |
| SouthernStarEnergyInc | Affiliate | 9 |
| SteelVaultCorp | Affiliate | 12 |
| TomOnlineInc | Co-Branding | 25 |
| TubeMediaCorp | Affiliate | 25 |
| UsioInc | Affiliate | 17 |

## `demo/` : contrats publics en français pour la démonstration

Pas d'annotations : ces fichiers servent uniquement à la démo.

| Fichier | Document | Source |
|---|---|---|
| `FranceConnect_CGU_Utilisateurs_v1.7.pdf` | CGU du téléservice FranceConnect pour les usagers (DINUM, version 1.7 du 6 décembre 2021) | <https://www.franceconnect.gouv.fr/files/DINUM_NP_FranceConnect-CGU-Utilisateurs_V.1.7.pdf> |
| `HubEE_CGU_Portail_v2.1.pdf` | CGU du portail du Hub d'échange de l'État (DINUM, version 2.1.0) | <https://datapass.api.gouv.fr/cgus/20210212_dinum_hubee_cgu_v2_1_0_version_site.pdf> |

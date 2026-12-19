# GAN conditionnel sur Fashion-MNIST

Projet de deep learning, Master MSID (Université de Pau), 2026.

Implémentation en PyTorch d'un GAN conditionnel (Mirza et Osindero, 2014) entraîné avec la perte des moindres carrés : on choisit la catégorie de vêtement et le générateur produit une image de cette catégorie.

- Générateur : bruit de dimension 100 et embedding de la classe, couches denses de 128 à 1024 neurones, sortie tanh (1,5 M de paramètres)
- Discriminateur : image et embedding de la classe, 3 couches de 512 neurones avec dropout (0,9 M de paramètres)
- Adam (lr = 0,0002), lots de 64, 200 époques

Le notebook a été exécuté sur Google Colab avec GPU. Les poids, les pertes et les images sont enregistrés dans `resultats/` (ou dans Google Drive en modifiant `drive_path`), et l'entraînement reprend à la dernière époque sauvegardée.

#ifndef EXERCICE_4
#define EXERCICE_4

#include "load_mnist.h"

#define NB_ENTREES 784 //784 pixels de l'image
#define NB_CACHES 100 //100 neurones de la couche cachée
#define NB_SORTIES 10 //10 neurones de la couche de sortie

//déclaration de mes fonctions du perceptron multicouches
void initilisation_poids();
void propagation_avant ();
float sigmoide(float x);
void normaliser_image (image *img);
void delta_caches ();
void delta_sortie (unsigned char label_attendu);
void maj_des_poids ();
int prediction();
void entrainer_reseau (image *img, FILE *fichier, int *images_traitees);
float calculer_erreur_entrainement(int p, image *img);
float evaluer_reseau (image *img);

#endif
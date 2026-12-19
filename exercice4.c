#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#include "exercice4.h"
#include "load_mnist.h"

float W1[NB_CACHES][NB_ENTREES]; // 78 400 --> poids entre les entrées et les 100 neurones caches
float W2[NB_SORTIES][NB_CACHES]; // 1 000 --> poids entre les caches et les 10 neurones de sortie
float X_normalises[NB_ENTREES]; //pixels normalises
float X_caches[NB_CACHES]; //activation neurones caches
float X_sorties[NB_SORTIES]; //activation neurones de sortie
float stock_deltas_sorties[NB_SORTIES];//tableau qui conserve les 10 deltas sortie
float stock_deltas_caches[NB_CACHES];//tableau qui conserve les 100 deltas caches
float eps = 0.05f;

//Transforme les pixels en valeurs comprises entre 0 et 1
void normaliser_image (image *img){

    for (int i = 0; i < NB_ENTREES; i++){
        X_normalises[i] = img->imgbuf[i]/255.0f;
    }
}

void initilisation_poids(){

    //on initalise les poids aléatoirement de W1
    for (int i = 0; i < NB_CACHES; i++)
    {
        for (int j = 0; j < NB_ENTREES; j++)
        {
            W1[i][j] = (float)rand() / RAND_MAX / NB_CACHES;
        }        
    }

    //on initalise les poids aléatoirement de W2
    for (int i = 0; i < NB_SORTIES; i++)
    {
        for (int j = 0; j < NB_CACHES; j++)
        {
            W2[i][j] = (float)rand() / RAND_MAX / NB_SORTIES;
        }        
    }
}

//Calcul des activations cachees et activations de sorties
void propagation_avant (){

    //Calcul de potentiel pour les neurones caches (connectés aux neurones d'entres)
    for (int i = 0; i < NB_CACHES; i++){
        float potentiel = 0.0f;

        for (int j = 0; j < NB_ENTREES; j++){
            potentiel += W1[i][j] * X_normalises[j];
        }
        //sigmoide pour transformer mon potentiel en valeur entre 0 et 1 que je stocke dans X_caches
        X_caches[i] = sigmoide(potentiel);
    }

    //Calcul de potentiel pour les neurones de sortie (connectés aux neurones caches)
    for (int i = 0; i < NB_SORTIES; i++){
        float potentiel = 0.0f;

        for (int j = 0; j < NB_CACHES; j++){
            potentiel += W2[i][j] * X_caches[j];
        }
        //sigmoide pour transformer mon potentiel en valeur entre 0 et 1 que je stocke dans X_sorties
        X_sorties[i] = sigmoide(potentiel);
    }
}

float sigmoide(float x){
    return 1.0f/(1.0f + expf(-x));
}

//les 10 deltas de sortie --> valeur attendue de 0 ou 1 pour chaque neurone de sortie
void delta_sortie (unsigned char label_attendu){
    int Y;

    //pour chaque neurone de sortie, je détermine le chiffre attendu (0 ou 1)
    for (int i = 0; i < NB_SORTIES; i++){

        if (label_attendu == i){
            Y = 1;
        }else{
            Y = 0;
        }

        stock_deltas_sorties[i] = X_sorties[i] * (1 - X_sorties[i]) * (Y - X_sorties[i]);
    }
}

//les 100 deltas cachés
void delta_caches (){

    for (int i = 0; i < NB_CACHES; i++){

        float somme_neurones = 0.0f;

        for (int j = 0; j < NB_SORTIES; j++){
            somme_neurones += W2[j][i] * stock_deltas_sorties[j];
        }
        stock_deltas_caches[i] = X_caches[i] * (1 - X_caches[i]) * (somme_neurones);
    }
}

//On met à jour les poids de W1 et W2
void maj_des_poids (){

    //maj de W2
    for (int i = 0; i < NB_SORTIES; i++){

        for (int j = 0; j < NB_CACHES; j++){
            W2[i][j] += eps * stock_deltas_sorties[i] * X_caches[j];
        }
    }

    //maj de W1
    for (int i = 0; i < NB_CACHES; i++){

        for (int j = 0; j < NB_ENTREES; j++){
            W1[i][j] += eps * stock_deltas_caches[i] * X_normalises[j];
        }
    }
}

//retourne l'indice du chiffre prédit
int prediction (){
    float valeur_max = X_sorties[0];
    int indice_max = 0;

    for (int i = 1; i < NB_SORTIES; i++){
        if (X_sorties[i] > valeur_max){
            valeur_max = X_sorties[i];
            indice_max = i;
        }
    }
    return indice_max;
}

//je fais apprendre le réseau en modifiant ses poids
void entrainer_reseau(image *img, FILE *fichier, int *images_traitees) {

    open_training_files();

    for (int i = 0; i < 60000; i++) {
        read_training_image(i, img);
        normaliser_image(img);
        propagation_avant();
        delta_sortie(img->label);
        delta_caches();
        maj_des_poids();

        (*images_traitees)++;

        // Mesure toutes les 1000 images
        if ((*images_traitees) % 1000 == 0) {

            // Fermer les fichiers avant l'évaluation
            close_training_files();

            float erreur = calculer_erreur_entrainement(1000, img);

            fprintf(fichier, "%d %.6f\n",
                    *images_traitees, erreur);

            fflush(fichier);

            // Reprendre l'entraînement
            open_training_files();
        }
    }

    close_training_files();
}

//tester le réseau sur p images sans venir modifier les poids
//cette fonction intervient apres entrainer_reseau
float calculer_erreur_entrainement(int p, image *img){

    float cpt_erreurs = 0;
    open_training_files();

    for (int i = 0; i < p; i++){
        int choix = rand() % 60000;
        read_training_image(choix, img);
        normaliser_image(img);
        propagation_avant();
        int chiffre_predit = prediction();

        if (chiffre_predit != img->label){
            cpt_erreurs ++;
        }
    }
    close_training_files();
    return (float)cpt_erreurs;

}

//Je mesure les performances sans changer mes poids sur les fichiers de test
float evaluer_reseau (image *img){
    float cpt_erreurs = 0;

    open_test_files();
    for (int i = 0; i < 10000; i++){
        read_test_image(i, img);
        normaliser_image(img);
        propagation_avant();
        int chiffre_predit = prediction();

        if (chiffre_predit != img->label){
            cpt_erreurs ++;
        }
    }
    close_test_files();
    return (float)cpt_erreurs/10000 * 100;
}


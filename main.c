#include <stdlib.h>
#include <stdio.h>
#include <time.h>

#include "load_mnist.h"
#include "exercice4.h"



char gl[10] = {' ','.',':','-','=','+','*','#','%','@'};
char bigl[96] = 
"@MBHENR#KWXDFPQASUZbdehx*8Gm&04LOVYkpq5Tagns69owz$CIu23Jcfry%1v7l+it[]{}?j|()=~!-/<>^^^_';,:`. ";




void print_image(image* img){
int i;
char grey_level;

/* print the image "pixels" in grey_level using ascii*/
for (i=0;i< __SIZE_IMAGE* __SIZE_IMAGE;i++){
        /* grey scale ascii art*/
	
	grey_level=(img->imgbuf[i])/2.7;
	printf("%c ",bigl[grey_level]);

	if (i%__SIZE_IMAGE==0) printf("\n");
	}

/* print the label */

printf("label : %d \n",img->label);

}

void afficher_courbe_apprentissage(void) {
    FILE *gnuplot = popen("gnuplot", "w");

    if (gnuplot == NULL) {
        perror("Impossible de lancer Gnuplot");
        return;
    }

    fprintf(gnuplot, "set terminal gif size 1800,1000 font 'Sans,12'\n");
    fprintf(gnuplot, "set output 'courbe_apprentissage.gif'\n");

    fprintf(gnuplot, "set title 'Evolution de l erreur d apprentissage'\n");
    fprintf(gnuplot, "set xlabel 'Nombre total d images traitees'\n");
    fprintf(gnuplot, "set ylabel 'Erreur d apprentissage'\n");
    fprintf(gnuplot, "set yrange [0:1000]\n");
    fprintf(gnuplot, "set grid\n");

    //fprintf(gnuplot, "plot 'erreur_apprentissage.txt' using 1:2 with linespoints title 'Erreur'\n");
    fprintf(gnuplot,
    "plot 'erreur_apprentissage.txt' using 1:2 with lines "
    "lw 2 dt 2 lc rgb '#0000FF' title 'Erreur totale'\n");

    fprintf(gnuplot, "set output\n");

    pclose(gnuplot);
}


int main() {
srand(time(0));
initilisation_poids();
image ret;
int images_traitees = 0;

float erreur;
float seuil = 20.0f;
int iteration = 1;

//read_training_image(rand()%60000,&ret);
//print_image(&ret);

FILE *fichier = fopen("erreur_apprentissage.txt", "w");

if (fichier == NULL) {
    perror("Erreur lors de l'ouverture du fichier");
    return 1;
}

//premiere boucle d'apprentissage pour set l'erreur
erreur = calculer_erreur_entrainement(1000, &ret);
fprintf(fichier, "%d %.6f\n", images_traitees, erreur);
printf("Erreur initiale : %.4f\n", erreur);

while (erreur > seuil){
	iteration++;
	//Phase entrainement et mesure d'erreur
	entrainer_reseau(&ret, fichier, &images_traitees);
	erreur = calculer_erreur_entrainement(1000, &ret);
    printf("Images traitees : %d | Erreur : %.4f\n", images_traitees, erreur);
}
printf("\n");
printf("\nNombre d'images traitees : %d\n", images_traitees);

float erreur_test = evaluer_reseau(&ret);
float taux_reconnaissance = 100 - erreur_test;
printf("Erreur sur les images de test : %.2f %%\n", erreur_test);
printf("Taux de reconnaissance sur les images de test : %.2f %%\n", taux_reconnaissance);

fclose(fichier);

afficher_courbe_apprentissage();

return 0;
}

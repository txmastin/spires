#ifndef NEURON_H
#define NEURON_H

#include "neurons/lif_discrete.h"
#include "neurons/lif_bio.h"
#include "neurons/flif_caputo.h"
#include "neurons/flif_gl.h"
#include "neurons/flif_diffusive.h"
#include "neurons/flif_gl_linear.h"
#include "neurons/lif_powerlaw_refractory.h"


enum neuron_type {
    LIF_DISCRETE,
    LIF_BIO,
    FLIF_CAPUTO,
    FLIF_GL,
    FLIF_DIFFUSIVE,
    FLIF_GL_LINEAR
    LIF_POWERLAW_REFRACTORY
};

void* init_neuron(enum neuron_type type, double *neuron_params, double dt, void **shared_neuron_data);
void update_neuron(void *neuron, enum neuron_type type, double input, double dt);
void free_neuron(void *neuron, enum neuron_type type);
double get_neuron_state(void *neuron, enum neuron_type type);
void set_neuron_state(void *neuron, enum neuron_type type, double V);
double get_neuron_spike(void *neuron, enum neuron_type type);

#endif // NEURON_H


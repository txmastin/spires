#ifndef FLIF_GL_LINEAR_H
#define FLIF_GL_LINEAR_H

/* Linear GL-FLIF neuron: the FLIF_GL update with threshold, reset and
 * refractory period removed, so V is the free membrane potential V^f
 * (eq:vfree in neuron_dropout_FOR.tex). The update arithmetic matches
 * flif_gl.c operation for operation, so this neuron reproduces FLIF_GL
 * with V_th = +inf bitwise. */

#include "flif_gl.h" /* MAX_MEM_LEN: one history cap shared by both GL neurons */

struct flif_gl_linear_neuron {
    double V_rest;
    double tau_m;
    double alpha;
    double bias;

    // Neuron state
    double V;           // Current (free) membrane potential

    // Internal state for self-contained simulation
    long internal_step; // Tracks the neuron's own "micro-steps"
    int mem_len;        // The actual size of the history buffer below

    // Memory components
    double * V_history;  // A circular buffer for recent voltage history
    double * coeffs;     // Pre-computed Grünwald-Letnikov coefficients (shared, not owned)
};

// Function Prototypes
struct flif_gl_linear_neuron* init_flif_gl_linear(double* params, double dt, double *coeffs);
void update_flif_gl_linear(struct flif_gl_linear_neuron* n, double input, double dt);
void free_flif_gl_linear(struct flif_gl_linear_neuron* n);

#endif // FLIF_GL_LINEAR_H

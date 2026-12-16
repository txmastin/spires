#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include "flif_gl_linear.h"


struct flif_gl_linear_neuron *init_flif_gl_linear(double *params, double dt, double *coeffs)
{
    struct flif_gl_linear_neuron* n = malloc(sizeof(struct flif_gl_linear_neuron));
    if (!n) return NULL;

    // Reads the same 8-slot parameter array as FLIF_GL, so a config switches
    // between the two by changing neuron_type alone:
    //   [0] V_th, [1] V_reset   ignored (no threshold, no reset)
    //   [2] V_rest, [3] tau_m, [4] alpha, [5] T_mem, [6] bias
    //   [7] t_ref               ignored (no refractory period)
    n->V_rest = params[2];
    n->tau_m  = params[3];
    n->alpha  = params[4];
    double T_mem = params[5]; // Memory duration
    n->bias = params[6];

    // copy coeffs:
    n->coeffs = coeffs;

    // Initialize internal state
    n->internal_step = 0;
    n->V = n->V_rest;

    // Setup the circular history buffer based on memory duration and micro-step dt
    n->mem_len = (T_mem > 0 && dt > 0) ? (int)(T_mem / dt) : 2000;
    if (n->mem_len > MAX_MEM_LEN) n->mem_len = MAX_MEM_LEN;

    n->V_history = malloc(n->mem_len * sizeof(double));
    if (!n->V_history) {
        free(n);
        return NULL;
    }

    // Initialize history buffer to the resting potential
    for (int i = 0; i < n->mem_len; i++) {
        n->V_history[i] = n->V_rest;
    }

    return n;
}

// The FLIF_GL update without threshold, reset or refractory period.
void update_flif_gl_linear(struct flif_gl_linear_neuron* n, double input, double dt)
{
    // Current position (head) in the circular buffer. coeffs[k] are
    // fixed-lag weights in absolute time steps.
    int head = n->internal_step % n->mem_len;

    // Get the voltage from the previous micro-step, V[n-1]
    int prev_idx = (head - 1 + n->mem_len) % n->mem_len;
    double V_prev = n->V_history[prev_idx];

    // 1. Calculate the history term using the circular buffer.
    double history = 0.0;
    int limit = (n->internal_step < n->mem_len) ? n->internal_step : n->mem_len - 1;
    for (int k = 1; k <= limit; k++) {
        int idx = (head - k + n->mem_len) % n->mem_len;
        history += n->coeffs[k] * n->V_history[idx];
    }

    // 2. Calculate the "right-hand side" of the differential equation.
    double rhs = (-(V_prev - n->V_rest) / n->tau_m) + input + n->bias;

    // 3. The direct update rule, using the micro-step dt from the reservoir.
    n->V = pow(dt, n->alpha) * rhs - history;

    // Store the newly calculated voltage in the history buffer at the current position
    n->V_history[head] = n->V;

    // Increment the neuron's internal micro-step counter
    n->internal_step++;
}

void free_flif_gl_linear(struct flif_gl_linear_neuron* n)
{
    if (!n) return;
    free(n->V_history);
    free(n);
}

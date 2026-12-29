#include <stdlib.h>
#include <time.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

/* Library include */
#include "spires.h"

/* Private backend headers */
#include "reservoir.h"
#include "neuron.h"
#include "synapse.h"
#include "spires_opt_agile.h"
#include "fault.h"


/* The public opaque handle wraps a backend pointer. */
struct spires_reservoir {
    struct reservoir *impl; /* owned */
};

/* Public opaque handle for internal fault structure. */
struct spires_fault_system {
	struct fault_system *impl; /* yes ahaha */
};

/* spires_neuron_type is cast straight across to the internal enum neuron_type
   in spires_reservoir_create, so every member must keep the same value in
   both. Add a pair here whenever a neuron type is added. */
_Static_assert((int)SPIRES_NEURON_LIF_DISCRETE == (int)LIF_DISCRETE,
               "spires_neuron_type and enum neuron_type have diverged");
_Static_assert((int)SPIRES_NEURON_LIF_BIO == (int)LIF_BIO,
               "spires_neuron_type and enum neuron_type have diverged");
_Static_assert((int)SPIRES_NEURON_FLIF_CAPUTO == (int)FLIF_CAPUTO,
               "spires_neuron_type and enum neuron_type have diverged");
_Static_assert((int)SPIRES_NEURON_FLIF_GL == (int)FLIF_GL,
               "spires_neuron_type and enum neuron_type have diverged");
_Static_assert((int)SPIRES_NEURON_FLIF_DIFFUSIVE == (int)FLIF_DIFFUSIVE,
               "spires_neuron_type and enum neuron_type have diverged");
_Static_assert((int)SPIRES_NEURON_FLIF_GL_LINEAR == (int)FLIF_GL_LINEAR,
               "spires_neuron_type and enum neuron_type have diverged");

/* The other public config enums are cast across the same way. */
_Static_assert((int)SPIRES_CONN_RANDOM == (int)RANDOM,
               "spires_connectivity_type and enum connectivity_type have diverged");
_Static_assert((int)SPIRES_CONN_SMALL_WORLD == (int)SMALL_WORLD,
               "spires_connectivity_type and enum connectivity_type have diverged");
_Static_assert((int)SPIRES_CONN_SCALE_FREE == (int)SCALE_FREE,
               "spires_connectivity_type and enum connectivity_type have diverged");

_Static_assert((int)SPIRES_SYNAPSE_SIMPLE == (int)SYNAPSE_SIMPLE,
               "spires_synapse_type and enum synapse_type have diverged");
_Static_assert((int)SPIRES_SYNAPSE_PSC_HOMOGENEOUS == (int)SYNAPSE_PSC_HOMOGENEOUS,
               "spires_synapse_type and enum synapse_type have diverged");
_Static_assert((int)SPIRES_SYNAPSE_PSC_HETEROGENEOUS == (int)SYNAPSE_PSC_HETEROGENEOUS,
               "spires_synapse_type and enum synapse_type have diverged");
_Static_assert((int)SPIRES_SYNAPSE_FRACTIONAL == (int)SYNAPSE_FRACTIONAL,
               "spires_synapse_type and enum synapse_type have diverged");
_Static_assert((int)SPIRES_SYNAPSE_FRACTIONAL_MULTIEXP == (int)SYNAPSE_FRACTIONAL_MULTIEXP,
               "spires_synapse_type and enum synapse_type have diverged");

_Static_assert((int)SPIRES_SYNAPSE_SPARSE == (int)SYNAPSE_SPARSE,
               "spires_synapse_backend and enum synapse_backend have diverged");
_Static_assert((int)SPIRES_SYNAPSE_DENSE == (int)SYNAPSE_DENSE,
               "spires_synapse_backend and enum synapse_backend have diverged");

_Static_assert((int)SPIRES_EI_PER_SYNAPSE == (int)EI_PER_SYNAPSE,
               "spires_ei_mode and enum ei_mode have diverged");
_Static_assert((int)SPIRES_EI_PER_NEURON == (int)EI_PER_NEURON,
               "spires_ei_mode and enum ei_mode have diverged");

_Static_assert((int)SPIRES_PLASTICITY_NONE == (int)PLASTICITY_NONE,
               "spires_plasticity_type and enum plasticity_type have diverged");
_Static_assert((int)SPIRES_PLASTICITY_STDP == (int)PLASTICITY_STDP,
               "spires_plasticity_type and enum plasticity_type have diverged");

/* --------------- lifecycle --------------- */
spires_status spires_reservoir_create(const spires_reservoir_config *cfg,
                                      spires_reservoir **out_r)
{
    if (!cfg || !out_r)
        return SPIRES_ERR_INVALID_ARG;

    if (cfg->num_neurons == 0 || cfg->num_inputs == 0 || cfg->num_outputs == 0) {
        fprintf(stderr, "num_neurons, num_inputs and num_outputs must be non-zero\n");
        return SPIRES_ERR_INVALID_ARG;
    }
    if ((unsigned)cfg->neuron_type > (unsigned)SPIRES_NEURON_LIF_POWERLAW_REFRACTORY) {
        fprintf(stderr, "unknown neuron_type %d\n", (int)cfg->neuron_type);
        return SPIRES_ERR_INVALID_ARG;
    }
    if ((unsigned)cfg->connectivity_type > (unsigned)SPIRES_CONN_SCALE_FREE) {
        fprintf(stderr, "unknown connectivity_type %d\n", (int)cfg->connectivity_type);
        return SPIRES_ERR_INVALID_ARG;
    }
    /* Every neuron model reads its parameters from this array; there are no
     * built-in defaults, so NULL would be dereferenced during construction. */
    if (!cfg->neuron_params) {
        fprintf(stderr, "neuron_params must be set; see the layout for neuron_type %d\n",
                (int)cfg->neuron_type);
        return SPIRES_ERR_INVALID_ARG;
    }

    /* Validate dt once, up front (strict: 1.0 must be an integer multiple of dt) */
    if (cfg->dt <= 0.0 || cfg->dt > 1.0) {
        fprintf(stderr, "dt must be in (0, 1.0]\n");
        return SPIRES_ERR_INVALID_ARG;
    }
    double steps_d = 1.0 / cfg->dt;
    int steps = (int)llround(steps_d);
    if (steps < 1 || fabs(steps_d - (double)steps) > 1e-12) {
        fprintf(stderr, "To ensure proper time simulation, dt must evenly divide 1.0 (1/dt≈%.12f)\n", steps_d);
        return SPIRES_ERR_INVALID_ARG;
    }

    if (cfg->plasticity_type != SPIRES_PLASTICITY_NONE) {
        /* Linear neurons transmit gain*V + offset, but the STDP traces
         * accumulate the transmitted values as if they were 0/1 spikes.
         * Checked first so the real reason is reported. */
        if (cfg->neuron_type == SPIRES_NEURON_FLIF_GL_LINEAR) {
            fprintf(stderr, "plasticity is not supported for "
                            "SPIRES_NEURON_FLIF_GL_LINEAR\n");
            return SPIRES_ERR_INVALID_ARG;
        }
        if (!cfg->plasticity_params) {
            fprintf(stderr, "plasticity_params must be set when plasticity is enabled\n");
            return SPIRES_ERR_INVALID_ARG;
        }
        /* This type keeps its own flat weight array instead of wrapping
         * simple_synapse_data, so the shared traversal does not reach it.
         * Refuse rather than silently leaving weights fixed. */
        if (cfg->synapse_type == SPIRES_SYNAPSE_PSC_HETEROGENEOUS) {
            fprintf(stderr, "plasticity is not implemented for "
                            "SPIRES_SYNAPSE_PSC_HETEROGENEOUS\n");
            return SPIRES_ERR_INVALID_ARG;
        }
        /* The rules are selected by presynaptic identity, which only exists
         * under Dale's law. Inferring it from the weight fails once a weight
         * reaches zero: the sign is gone and the synapse switches rules. */
        if (cfg->ei_mode != SPIRES_EI_PER_NEURON) {
            fprintf(stderr, "plasticity requires ei_mode = SPIRES_EI_PER_NEURON\n");
            return SPIRES_ERR_INVALID_ARG;
        }
    }

    enum connectivity_type conn = (enum connectivity_type)cfg->connectivity_type;
    enum neuron_type ntype = (enum neuron_type)cfg->neuron_type;
    enum synapse_type stype = (enum synapse_type)cfg->synapse_type;
    enum synapse_backend sbackend = (enum synapse_backend)cfg->synapse_backend;

    struct reservoir_params params = {
        .num_neurons       = cfg->num_neurons,
        .num_inputs        = cfg->num_inputs,
        .num_outputs       = cfg->num_outputs,
        .spectral_radius   = cfg->spectral_radius,
        .ei_ratio          = cfg->ei_ratio,
        .input_strength    = cfg->input_strength,
        .connectivity      = cfg->connectivity,
        .dt                = cfg->dt,          /* same dt flows to backend */
        .connectivity_type = conn,
        .neuron_type       = ntype,
        .neuron_params     = cfg->neuron_params,
        .synapse_type      = stype,
        .synapse_backend   = sbackend,
        .synapse_params    = cfg->synapse_params,
        .ei_mode           = (enum ei_mode)cfg->ei_mode,
        .plasticity_type   = (enum plasticity_type)cfg->plasticity_type,
        .plasticity_params = cfg->plasticity_params,
        .seed              = cfg->seed,
        .use_washout       = cfg->use_washout,
        .washout           = cfg->washout,
    };

    struct reservoir *impl = create_reservoir(&params);
    if (!impl)
        return SPIRES_ERR_INTERNAL;

    if (init_reservoir(impl) != 0) {
        free_reservoir(impl);
        return SPIRES_ERR_INTERNAL;
    }

    spires_reservoir *r = malloc(sizeof(*r));
    if (!r) {
        free_reservoir(impl);
        return SPIRES_ERR_ALLOC;
    }
    r->impl = impl;
    *out_r  = r;
    return SPIRES_OK;
}

void spires_reservoir_destroy(spires_reservoir *r)
{
    if (!r)
        return;
    if (r->impl)
        free_reservoir(r->impl);
    free(r);
}

spires_status spires_reservoir_reset(spires_reservoir *r)
{
    if (!r || !r->impl)
        return SPIRES_ERR_INVALID_ARG;
    reset_reservoir(r->impl);
    return SPIRES_OK;
}

/* --------------- stepping --------------- */
spires_status spires_step(spires_reservoir *r, const double *u_t)
{
    if (!r || !r->impl)
        return SPIRES_ERR_INVALID_ARG;

    step_reservoir(r->impl, u_t);
    return SPIRES_OK;
}


/* --------------- running ---------------- */
double *spires_run(spires_reservoir *r, const double *input_series, size_t series_length)
{
    if (!r || !r->impl || !input_series)
        return NULL;
    /* backend function returns malloc'd predictions; caller frees */
    return run_reservoir(r->impl, (double *)input_series, series_length);
}


spires_status spires_run_into(spires_reservoir *r, const double *input_series,
                              size_t series_length, double *output_buffer)
{
    if (!r || !r->impl || !input_series || !output_buffer)
        return SPIRES_ERR_INVALID_ARG;
    if (run_reservoir_into(r->impl, (double *)input_series, series_length,
                           output_buffer) != EXIT_SUCCESS)
        return SPIRES_ERR_INTERNAL;
    return SPIRES_OK;
}

/* Nondeterministic seed. Mixes wall-clock time with a stack address so that
 * two processes starting in the same clock tick still differ. Deliberately
 * not called anywhere internally -- the caller opts in. */
uint64_t spires_random_seed(void)
{
    uint64_t t = (uint64_t)time(NULL);
    uint64_t c = (uint64_t)clock();
    uint64_t a = (uint64_t)(uintptr_t)&t;
    uint64_t x = t ^ (c << 21) ^ (a << 32) ^ (a >> 17);
    /* splitmix64 finaliser, so nearby inputs give well-separated seeds */
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* --------------- training --------------- */
spires_status spires_train_online(spires_reservoir *r,
                                  const double *target_vec, double lr)
{
    if (!r || !r->impl || !target_vec)
        return SPIRES_ERR_INVALID_ARG;
    /* backend function expects non-const; we know it only reads */
    train_output_iteratively(r->impl, (double *)target_vec, lr);
    return SPIRES_OK;
}

spires_status spires_train_ridge(spires_reservoir *r,
                                 const double *input_series,
                                 const double *target_series,
                                 size_t series_length, double lambda)
{
    if (!r || !r->impl || !input_series || !target_series)
        return SPIRES_ERR_INVALID_ARG;
    if (r->impl->use_washout && r->impl->washout >= series_length) {
        fprintf(stderr, "washout (%zu) leaves no states to train on (series_length %zu)\n",
                r->impl->washout, series_length);
        return SPIRES_ERR_INVALID_ARG;
    }
    train_output_ridge_regression(r->impl,
                                  (double *)input_series,
                                  (double *)target_series,
                                  series_length, lambda);
    return SPIRES_OK;
}

spires_status spires_train_rls(spires_reservoir *r,
                               const double *input_series,
                               const double *target_series,
                               size_t series_length,
                               double delta, double lambda)
{
    if (!r || !r->impl || !input_series || !target_series)
        return SPIRES_ERR_INVALID_ARG;
    if (r->impl->use_washout && r->impl->washout >= series_length) {
        fprintf(stderr, "washout (%zu) leaves no states to train on (series_length %zu)\n",
                r->impl->washout, series_length);
        return SPIRES_ERR_INVALID_ARG;
    }
    train_output_rls(r->impl,
                     (double *)input_series,
                     (double *)target_series,
                     series_length, delta, lambda);
    return SPIRES_OK;
}

/* --------------- state --------------- */
double *spires_copy_reservoir_state(spires_reservoir *r)
{
    if (!r || !r->impl)
        return NULL;
    /* backend returns malloc'd buffer; caller must free */
    return copy_reservoir_state(r->impl);
}

spires_status spires_read_reservoir_state(spires_reservoir *r, double *buffer)
{
    if (!r || !r->impl || !buffer) {
        fprintf(stderr, "Error reading reservoir state, buffer not initialized!\n");
        return SPIRES_ERR_INVALID_ARG;
    }
    read_reservoir_state(r->impl, buffer);
    return SPIRES_OK;
}

spires_status spires_read_spike_state(spires_reservoir *r, double *buffer)
{
    if (!r || !r->impl || !buffer)
        return SPIRES_ERR_INVALID_ARG;
    read_reservoir_spikes(r->impl, buffer);
    return SPIRES_OK;
}

spires_status spires_read_output_state(spires_reservoir *r, double *buffer)
{
    if (!r || !r->impl || !buffer)
        return SPIRES_ERR_INVALID_ARG;
    read_reservoir_output(r->impl, buffer);
    return SPIRES_OK;
}

/* The buffer_size check lives in read_reservoir_input. */
spires_status spires_read_input_currents(const spires_reservoir *r, double *buffer,
                                         size_t buffer_size)
{
    if (!r || !r->impl || !buffer)
        return SPIRES_ERR_INVALID_ARG;
    if (read_reservoir_input(r->impl, buffer, buffer_size) != 0)
        return SPIRES_ERR_INVALID_ARG;
    return SPIRES_OK;
}

spires_status spires_set_linear_output(spires_reservoir *r,
                                       const double *gain, const double *offset)
{
    if (!r || !r->impl)
        return SPIRES_ERR_INVALID_ARG;
    return set_linear_output(r->impl, gain, offset) == 0 ? SPIRES_OK
                                                         : SPIRES_ERR_INVALID_ARG;
}

double *spires_copy_weights(const spires_reservoir *r)
{
    if (!r || !r->impl)
        return NULL;
    return copy_reservoir_weights(r->impl);
}

spires_status spires_read_weights(const spires_reservoir *r, double *buffer)
{
    if (!r || !r->impl || !buffer)
        return SPIRES_ERR_INVALID_ARG;
    read_reservoir_weights(r->impl, buffer);
    return SPIRES_OK;
}

/* Raw W_in; input_strength is not read or copied (see spires.h). The
 * buffer_size check lives in read_reservoir_input_weights. */
spires_status spires_read_input_weights(const spires_reservoir *r, double *buffer,
                                        size_t buffer_size)
{
    if (!r || !r->impl || !buffer)
        return SPIRES_ERR_INVALID_ARG;
    if (read_reservoir_input_weights(r->impl, buffer, buffer_size) != 0)
        return SPIRES_ERR_INVALID_ARG;
    return SPIRES_OK;
}

double *spires_copy_readout(const spires_reservoir *r)
{
    if (!r || !r->impl)
        return NULL;
    return copy_reservoir_readout(r->impl);
}

spires_status spires_read_readout(const spires_reservoir *r, double *buffer)
{
    if (!r || !r->impl || !buffer)
        return SPIRES_ERR_INVALID_ARG;
    read_reservoir_readout(r->impl, buffer);
    return SPIRES_OK;
}

spires_status spires_compute_output(spires_reservoir *r, double *out)
{
    if (!r || !r->impl || !out)
        return SPIRES_ERR_INVALID_ARG;

    /* backend compute_output(struct reservoir*, double* out) -> 0 on success */
    if (compute_output(r->impl, out) != 0)
        return SPIRES_ERR_INTERNAL;

    return SPIRES_OK;
}

/* --------------- coarse-graining --------------- */
spires_status spires_coarse_grain(const spires_reservoir *r,
                                  double weight_threshold,
                                  spires_reservoir **out_r)
{
    if (!r || !r->impl || !out_r)
        return SPIRES_ERR_INVALID_ARG;
    /* Unsupported, not an internal failure: report it as a bad argument
     * (coarse_grain_reservoir refuses it too). */
    if (r->impl->neuron_type == FLIF_GL_LINEAR) {
        fprintf(stderr, "coarse-graining is not supported for "
                        "SPIRES_NEURON_FLIF_GL_LINEAR\n");
        return SPIRES_ERR_INVALID_ARG;
    }

    struct reservoir *impl = coarse_grain_reservoir(r->impl, weight_threshold);
    if (!impl)
        return SPIRES_ERR_INTERNAL;

    spires_reservoir *new_r = malloc(sizeof(*new_r));
    if (!new_r) {
        free_reservoir(impl);
        return SPIRES_ERR_ALLOC;
    }
    new_r->impl = impl;
    *out_r = new_r;
    return SPIRES_OK;
}

/* --------------- introspection --------------- */
size_t spires_num_neurons(const spires_reservoir *r)
{
    return (r && r->impl) ? r->impl->num_neurons : 0;
}

size_t spires_num_inputs(const spires_reservoir *r)
{
    return (r && r->impl) ? r->impl->num_inputs : 0;
}

size_t spires_num_outputs(const spires_reservoir *r)
{
    return (r && r->impl) ? r->impl->num_outputs : 0;
}

/* ---------------- Fault Injection ------------- */
/* spires_fault_type is cast straight across to the internal enum fault_type,
   so the two must stay in lockstep -- including when the commented-out members
   they both carry get uncommented. */
_Static_assert((int)SPIRES_FAULT_NONE == (int)NONE,
               "spires_fault_type and enum fault_type have diverged");
_Static_assert((int)SPIRES_FAULT_CLAMP_LOW == (int)CLAMP_LOW,
               "spires_fault_type and enum fault_type have diverged");

// make sure reservoir is already created before calling.
spires_status spires_create_fault_system(const spires_reservoir *r, spires_fault_type fault_type, unsigned int neuron_seed, double fault_state, spires_fault_system **out_fs)
{
	if (!r || !r->impl || !out_fs)
		return SPIRES_ERR_INVALID_ARG;

	enum fault_type fault_type_internal = (enum fault_type)fault_type;
	struct fault_system *impl = create_fault_system(r->impl, fault_type_internal, neuron_seed, fault_state); // also initializes
	if (!impl)
		return SPIRES_ERR_INTERNAL;
	spires_fault_system *fs = malloc(sizeof(*fs));
	if (!fs) {
		free_fault_system(impl);
		return SPIRES_ERR_ALLOC;
	}
	fs->impl = impl;
	*out_fs = fs;
	return SPIRES_OK;
}

void spires_destroy_fault_system(spires_fault_system *fs)
{
	if (!fs)
    	return;
    if (fs->impl)
        free_fault_system(fs->impl);
    free(fs);
}

spires_status spires_generate_fault(spires_reservoir *r, spires_fault_system *fs)
{
    if (!r || !fs || !r->impl || !fs->impl)
        return SPIRES_ERR_INVALID_ARG;

    /* FAULT_EXHAUSTED folds into SPIRES_ERR_INTERNAL rather than adding a
       public status code: it isn't SPIRES_OK (nothing was injected), so a
       caller looping "inject until dead" still terminates. */
    if (generate_fault(r->impl, fs->impl) != FAULT_OK)
        return SPIRES_ERR_INTERNAL;
    return SPIRES_OK;
}

spires_status spires_fault_neuron(spires_reservoir *r, spires_fault_system *fs, size_t neuron_idx)
{
    if (!r || !fs || !r->impl || !fs->impl || neuron_idx >= r->impl->num_neurons
        || r->impl->failed_neurons[neuron_idx])
        return SPIRES_ERR_INVALID_ARG;

    if (fault_neuron(r->impl, fs->impl, neuron_idx) != FAULT_OK)
        return SPIRES_ERR_INTERNAL;
    return SPIRES_OK;
}

spires_status spires_restore_reservoir(spires_reservoir *r, spires_fault_system *fs)
{
    if (!r || !fs || !r->impl || !fs->impl)
        return SPIRES_ERR_INVALID_ARG;
    /* A5: a scaled reservoir is never restored (restore would rewrite only the
       failed rows and columns, leaving the survivors scaled). Destroy it and
       build a fresh one from (config, seed) instead. */
    if (r->impl->weights_scaled)
        return SPIRES_ERR_INVALID_ARG;

    if (restore_reservoir(r->impl, fs->impl) != FAULT_OK)
        return SPIRES_ERR_INTERNAL;
    return SPIRES_OK;
}

spires_status spires_restore_neuron(spires_reservoir *r, spires_fault_system *fs, size_t neuron_idx)
{
    if (!r || !fs || !r->impl || !fs->impl)
        return SPIRES_ERR_INVALID_ARG;
    /* A5: see spires_restore_reservoir. */
    if (r->impl->weights_scaled)
        return SPIRES_ERR_INVALID_ARG;

    if (restore_neuron(r->impl, fs->impl, neuron_idx) != FAULT_OK)
        return SPIRES_ERR_INTERNAL;
    return SPIRES_OK;
}

spires_status spires_scale_recurrent_weights(spires_reservoir *r, double c)
{
    if (!r || !r->impl)
        return SPIRES_ERR_INVALID_ARG;
    if (scale_recurrent_weights(r->impl, c) != 0)
        return SPIRES_ERR_INVALID_ARG;
    return SPIRES_OK;
}

/* ---------------- optimization ---------------- */
extern int spires_core_evaluate_config(const spires_reservoir_config *cfg,
                                       double log10_ridge,
                                       double data_fraction,
                                       int num_seeds,
                                       double time_limit_sec,
                                       double *metric_mean, double *metric_std,
                                       int *feasible);

static size_t snap_N(double x)
{
    /* Any whole neuron count within the search bounds [200, 1200]. */
    return (size_t)llround(fmin(1200.0, fmax(200.0, x)));
}
static int snap_topo(double t)
{
    int k = (int)llround(t);
    if (k < 0) k = 0; if (k > 2) k = 2;
    return k;
}

struct opt_ctx
{
    const spires_reservoir_config *base;  /* not owned */
    const double *x;                      /* input data */
    const double *y;                      /* target series */
    size_t n;                             /* series length */
    int n_params;                         /* length of neuron_params for base->neuron_type */
    int alpha_index;                      /* index of the fractional order α, or -1 if none */
};

/* Parameter layout of each neuron model (see the init_* functions in
 * src/neurons/). Only the fractional-order models have an α for the
 * optimizer to tune; the power-law refractory neuron's params[4] is the
 * exponent of its refractory distribution, not a fractional order. */
#define OPT_MAX_NEURON_PARAMS 9
static void neuron_param_layout(spires_neuron_type t, int *n_params, int *alpha_index)
{
	switch (t) {
	case SPIRES_NEURON_LIF_DISCRETE:            *n_params = 4; *alpha_index = -1; break;
	case SPIRES_NEURON_LIF_BIO:                 *n_params = 4; *alpha_index = -1; break;
	case SPIRES_NEURON_FLIF_CAPUTO:             *n_params = 9; *alpha_index =  6; break;
	case SPIRES_NEURON_FLIF_GL:                 *n_params = 8; *alpha_index =  4; break;
	case SPIRES_NEURON_LIF_POWERLAW_REFRACTORY: *n_params = 7; *alpha_index = -1; break;
	default:                                    *n_params = 0; *alpha_index = -1; break;
	}
}

static double eval_mse(spires_reservoir *r,
		       const double *x, const double *y,
		       size_t off, size_t len,
		       size_t din, size_t dout)
{
	double *yhat = (double *)malloc(sizeof(double) * (dout ? dout : 1));
	if (!yhat)
		return INFINITY;

	const double *x_base = x + off * din;
	const double *y_base = y + off * dout;

	double se = 0.0;

	for (size_t t = 0; t < len; t++) {
		const double *u_t = x_base + t * din;

		/* advance one step */
		if (spires_step(r, u_t) != SPIRES_OK) {
			free(yhat);
			return INFINITY;
		}

		/* read current outputs (length = dout) */
		if (spires_compute_output(r, yhat) != SPIRES_OK) {
			free(yhat);
			return INFINITY;
		}

		/* accumulate squared error across outputs */
		const double *y_t = y_base + t * dout;
		for (size_t o = 0; o < dout; o++) {
			double e = y_t[o] - yhat[o];
			se += e * e;
		}
	}

	free(yhat);

	/* average over all time steps and outputs */
	if (len == 0 || dout == 0)
		return INFINITY;

	return se / (double)(len * dout);
}

/* adapter called by AGILE each time */
static int eval_adapter(const struct spires_opt_params *pr,
			const struct spires_budget *budget,
			void *user_ctx,
			double *metric_mean, double *metric_std,
			int *feasible)
{
	const struct opt_ctx *ctx = (const struct opt_ctx *)user_ctx;

	/* clone and override tuned fields */
	spires_reservoir_config cfg = *ctx->base;
	cfg.num_neurons       = snap_N(pr->n_cont);
	cfg.spectral_radius   = pr->spectral_radius;
	cfg.input_strength    = pr->input_gain;
	cfg.connectivity      = pr->connectivity;
	cfg.ei_ratio          = pr->e_over_i;
	cfg.connectivity_type = (spires_connectivity_type) snap_topo(pr->topo_cont);

	/* Tune α on a private copy: the caller's array is never written, and
	 * every reservoir built from this copy is destroyed before we return. */
	double params[OPT_MAX_NEURON_PARAMS];
	memcpy(params, ctx->base->neuron_params, (size_t)ctx->n_params * sizeof *params);
	if (ctx->alpha_index >= 0)
		params[ctx->alpha_index] = pr->alpha;
	cfg.neuron_params = params;

        const size_t din  = cfg.num_inputs  ? cfg.num_inputs  : 1;
        const size_t dout = cfg.num_outputs ? cfg.num_outputs : 1;

	/* split train/valid by data_fraction */
	size_t n_train = (size_t)((double)ctx->n * fmax(0.0, fmin(1.0, budget->data_fraction)));
	if (n_train < 8 || ctx->n <= n_train) {
		*feasible = 0;
		*metric_mean = 0.0;
		*metric_std  = 1.0;
		return 0;
	}
	size_t n_valid = ctx->n - n_train;

	const int seeds = budget->num_seeds > 0 ? budget->num_seeds : 1;
	double sum = 0.0, sum2 = 0.0;
	int ok = 0;

	for (int s = 0; s < seeds; s++) {
		/* One independent network per repeat: the same seed always gives the
		 * same network, so without this every repeat would be identical and
		 * metric_std would be zero. Repeat 0 is the caller's own seed. */
		cfg.seed = ctx->base->seed + 0x9E3779B97F4A7C15ULL * (uint64_t)s;
		spires_reservoir *r = NULL;
		if (spires_reservoir_create(&cfg, &r) != SPIRES_OK || !r)
			continue;

		/* train ridge on train slice */
		const double *x_train = ctx->x + 0;
		const double *y_train = ctx->y + 0;
		const double lambda = pow(10.0, pr->log10_ridge);

		if (spires_train_ridge(r, x_train, y_train, n_train, lambda) != SPIRES_OK) {
			spires_reservoir_destroy(r);
			continue;
		}

		/* evaluate on holdout */
		if (spires_reservoir_reset(r) != SPIRES_OK) {
			spires_reservoir_destroy(r);
			continue;
		}
		double mse = eval_mse(r, ctx->x, ctx->y, n_train, n_valid, din, dout);
		spires_reservoir_destroy(r);

		if (!isfinite(mse) || mse < 0.0)
			continue;

		/* convert to higher-is-better score */
		double metric = 1.0 / (1.0 + mse);
		sum  += metric;
		sum2 += metric * metric;
		ok++;
	}

	if (ok == 0) {
		*feasible = 0;
		*metric_mean = 0.0;
		*metric_std  = 1.0;
		return 0;
	}

	double mean = sum / (double)ok;
	double var  = fmax(0.0, (sum2 / (double)ok) - mean * mean);

	*metric_mean = mean;
	*metric_std  = sqrt(var);

	*feasible = 1;
	return 0;
}

int spires_optimize(const spires_reservoir_config *base_config,
		    const struct spires_opt_budget *budgets_pub,
		    int num_budgets,
		    const struct spires_opt_score *score_pub,
		    struct spires_opt_result *out_pub,
                    const double *input_series,
                    const double *target_series,
                    size_t series_length)
{
	if (!base_config || !budgets_pub || num_budgets <= 0 || !score_pub || !out_pub
	    || !base_config->neuron_params)
		return -1;

	int n_params, alpha_index;
	neuron_param_layout(base_config->neuron_type, &n_params, &alpha_index);
	if (n_params == 0)
		return -1;

	struct spires_budget *buds = (struct spires_budget *)calloc((size_t)num_budgets, sizeof(*buds));
	if (!buds) return -2;

	for (int i = 0; i < num_budgets; i++) {
		buds[i].data_fraction  = budgets_pub[i].data_fraction;
		buds[i].num_seeds      = budgets_pub[i].num_seeds;
		buds[i].time_limit_sec = budgets_pub[i].time_limit_sec;
	}

	struct spires_score_opts sopt = {
		.lambda_var  = score_pub->lambda_var,
		.use_auprc   = (score_pub->metric == SPIRES_METRIC_AUPRC)
	};

	struct spires_result ires = {0};
	struct opt_ctx ctx = {
            .base = base_config,
            .x = input_series,
            .y = target_series,
            .n = series_length,
            .n_params = n_params,
            .alpha_index = alpha_index
        };

	/* Start the search from the caller's configuration. The ridge starts at
	 * 1e-2, since the configuration has no ridge field, and α from the
	 * parameter array for the fractional models (unused otherwise). */
	const struct spires_opt_params start = {
		.alpha           = alpha_index >= 0 ? base_config->neuron_params[alpha_index] : 0.55,
		.spectral_radius = base_config->spectral_radius,
		.input_gain      = base_config->input_strength,
		.connectivity    = base_config->connectivity,
		.e_over_i        = base_config->ei_ratio,
		.log10_ridge     = -2.0,
		.n_cont          = (double)base_config->num_neurons,
		.topo_cont       = (double)base_config->connectivity_type
	};

	int rc = spires_optimize_with_agile(&start, eval_adapter, &ctx, buds, num_budgets, &sopt, &ires);
	free(buds);
	if (rc)
            return rc;

	/* map internal best to public result */
	out_pub->best_config = *base_config;
	out_pub->best_config.num_neurons       = snap_N(ires.best_params.n_cont);
	out_pub->best_config.spectral_radius   = ires.best_params.spectral_radius;
	out_pub->best_config.input_strength    = ires.best_params.input_gain;
	out_pub->best_config.connectivity      = ires.best_params.connectivity;
	out_pub->best_config.ei_ratio          = ires.best_params.e_over_i;
	out_pub->best_config.connectivity_type = (spires_connectivity_type)snap_topo(ires.best_params.topo_cont);

	out_pub->best_log10_ridge = ires.best_params.log10_ridge;
	out_pub->best_alpha       = alpha_index >= 0 ? ires.best_params.alpha : NAN;
	out_pub->metric_mean      = ires.best_metric_mean;
	out_pub->metric_std       = ires.best_metric_std;
	out_pub->best_score       = ires.best_score;
	return 0;
}

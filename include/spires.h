#ifndef SPIRES_H
#define SPIRES_H

/* Public, single-header API for spires.
 *
 * Outside users should only include this file:
 *     #include <spires.h>
 *
 * Coding style:
 *  - snake_case identifiers
 *  - typedefs only for user-facing enums/opaque handles/config
 *  - no hidden allocations in hot paths
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ----------------------------
 * Public status codes
 * ---------------------------- */
typedef enum {
    SPIRES_OK = 0,
    SPIRES_ERR_INVALID_ARG,
    SPIRES_ERR_ALLOC,
    SPIRES_ERR_INTERNAL
} spires_status;

/* Opaque handle (implementation is private) */
typedef struct spires_reservoir spires_reservoir;
typedef struct spires_fault_system spires_fault_system;

/* ----------------------------
 * Public enums mirroring backend options
 * (ordering should match your backend enums)
 * ---------------------------- */
typedef enum {
    SPIRES_CONN_RANDOM = 0,
    SPIRES_CONN_SMALL_WORLD,
    SPIRES_CONN_SCALE_FREE
} spires_connectivity_type;

typedef enum {
    SPIRES_NEURON_LIF_DISCRETE = 0,
    SPIRES_NEURON_LIF_BIO,
    SPIRES_NEURON_FLIF_CAPUTO,
    SPIRES_NEURON_FLIF_GL,
    SPIRES_NEURON_FLIF_DIFFUSIVE,
    /* GL fractional neuron with no threshold: transmits gain*V + offset
     * (spires_set_linear_output) instead of a spike. Same neuron_params
     * layout as FLIF_GL; V_th, V_reset and t_ref are ignored. Not supported
     * with plasticity or coarse-graining. Every synapse type works, but the
     * linear-FOR theory (neuron_dropout_FOR.tex) assumes SPIRES_SYNAPSE_SIMPLE:
     * the other types filter the transmitted values. */
    SPIRES_NEURON_FLIF_GL_LINEAR
    SPIRES_NEURON_LIF_POWERLAW_REFRACTORY  /* integer order; random power-law refractory period */
} spires_neuron_type;

/* Which synapse model governs the recurrent connections. Distinct from
 * spires_connectivity_type, which decides the topology (who's connected to
 * whom) rather than how a connection's weight is modeled. Future hot-swappable
 * models (distributional, biorealistic, memcapacitive, ...) are a separate,
 * later effort.
 *
 * synapse_params layout (see spires_reservoir_config.synapse_params below):
 *   SPIRES_SYNAPSE_SIMPLE:              unused.
 *   SPIRES_SYNAPSE_PSC_HOMOGENEOUS:      params[0] = tau_syn (shared by all
 *                                        connections; exponential PSC filter).
 *   SPIRES_SYNAPSE_PSC_HETEROGENEOUS:    params[0] = tau_min, params[1] =
 *                                        tau_max (per-connection tau sampled
 *                                        log-uniform on [tau_min, tau_max]).
 *   SPIRES_SYNAPSE_FRACTIONAL:           params[0] = alpha (0,1], params[1] =
 *                                        tau_syn, params[2] = T_mem (finite
 *                                        memory-window truncation). Exact
 *                                        GL-discretized fractional relaxation
 *                                        equation for synaptic current,
 *                                        tau_syn*D^alpha(I) = -I + spike(t) --
 *                                        impulse response is the Mittag-Leffler
 *                                        relaxation function, which reduces to
 *                                        SPIRES_SYNAPSE_PSC_HOMOGENEOUS at
 *                                        alpha=1. O(mem_len) per neuron per step.
 *   SPIRES_SYNAPSE_FRACTIONAL_MULTIEXP:  params[0] = alpha (target order),
 *                                        params[1] = tau_syn, params[2] =
 *                                        tau_min, params[3] = tau_max,
 *                                        params[4] = N (number of exponential
 *                                        components). Cheaper O(N) per neuron
 *                                        per step approximation of
 *                                        SPIRES_SYNAPSE_FRACTIONAL's
 *                                        Mittag-Leffler response, via the exact
 *                                        Mittag-Leffler spectral density
 *                                        discretized over N log-spaced
 *                                        timescales in [tau_min, tau_max] --
 *                                        expect it to track the exact model
 *                                        well inside that window and diverge
 *                                        outside it. */
typedef enum {
    SPIRES_SYNAPSE_SIMPLE = 0,
    SPIRES_SYNAPSE_PSC_HOMOGENEOUS,
    SPIRES_SYNAPSE_PSC_HETEROGENEOUS,
    SPIRES_SYNAPSE_FRACTIONAL,
    SPIRES_SYNAPSE_FRACTIONAL_MULTIEXP
} spires_synapse_type;

/* Storage/compute backend, applies to all synapse types above. Explicit,
 * user-selectable choice (not auto-switched): SPARSE (CSR) wins at low
 * connectivity (typical reservoir-computing topologies); DENSE (BLAS) can
 * win at higher connectivity. */
typedef enum {
    SPIRES_SYNAPSE_SPARSE = 0,
    SPIRES_SYNAPSE_DENSE
} spires_synapse_backend;

/* Sign assignment for recurrent weights. PER_SYNAPSE draws a sign per
 * connection; PER_NEURON is Dale's law. */
typedef enum {
    SPIRES_EI_PER_SYNAPSE = 0,
    SPIRES_EI_PER_NEURON
} spires_ei_mode;

/* Runtime weight plasticity. NONE leaves weights fixed after construction.
 *
 * plasticity_params layout for SPIRES_PLASTICITY_STDP:
 *   excitatory presynaptic neurons (asymmetric, weight-dependent):
 *     [0] tau_plus  [1] tau_minus  [2] lambda  [3] alpha
 *     [4] mu_plus   [5] mu_minus
 *   inhibitory presynaptic neurons (symmetric window):
 *     [6] tau       [7] eta        [8] rho_0
 *   shared:
 *     [9] w_max
 *
 * Which rule a synapse gets follows the presynaptic neuron's identity, so
 * plasticity requires ei_mode = SPIRES_EI_PER_NEURON.
 *
 * Plasticity is not supported for SPIRES_NEURON_FLIF_GL_LINEAR: the traces
 * assume 0/1 spikes. spires_reservoir_create returns SPIRES_ERR_INVALID_ARG. */
typedef enum {
    SPIRES_PLASTICITY_NONE = 0,
    SPIRES_PLASTICITY_STDP
} spires_plasticity_type;

typedef enum {
    SPIRES_FAULT_NONE = 0,
    // TRANSIENT, // Brief change in randomly chosen neuron structure/behavior (potential application: simulating radioactive environment)
    // METASTABLE, // Fast, (possibly) random spiking of randomly chosen neuron.
    // EDGE_FAULT, // Random neuron's individual edge weight(s) set to 0
    // GLOBAL, // Gaussian pertubation vector multiplied to all nonzero synapses
    // CLAMP_HIGH, // Clamps a random neuron's weights and activation to V_th
    SPIRES_FAULT_CLAMP_LOW // Clamps a random neuron's weights to 0 and activation to V_rest (or 0, not sure yet...)
} spires_fault_type;

/* ----------------------------
 * Creation-time configuration
 * (kept minimal; forwards to create_reservoir(...) as-is)
 * ---------------------------- */
typedef struct {
    size_t num_neurons;
    size_t num_inputs;
    size_t num_outputs;
    double spectral_radius;
    double ei_ratio;
    double input_strength;
    double connectivity;          /* density or similar per backend */
    double dt;
    spires_connectivity_type connectivity_type;
    spires_neuron_type       neuron_type;
    double *neuron_params;        /* forwarded to init_neuron; caller owns */
    spires_synapse_type      synapse_type;    /* default 0 = SPIRES_SYNAPSE_SIMPLE */
    spires_synapse_backend   synapse_backend; /* default 0 = SPIRES_SYNAPSE_SPARSE */
    spires_ei_mode           ei_mode;         /* default 0 = SPIRES_EI_PER_SYNAPSE */
    spires_plasticity_type   plasticity_type; /* default 0 = SPIRES_PLASTICITY_NONE */
    double *plasticity_params;    /* layout documented above; caller owns */
    double *synapse_params;       /* forwarded as-is; layout documented above per synapse_type; caller owns */
    /* Seed for this reservoir's own RNG. Weights, topology and readout
     * initialisation all draw from it, so the same seed and config always
     * produce the same network, and reservoirs may be built concurrently on
     * separate threads without interfering.
     *
     * 0 is an ordinary seed, not a sentinel: a zero-initialised config gives
     * a reproducible network rather than a different one each run. Pass
     * spires_random_seed() to opt in to per-run variation. */
    uint64_t seed;
    /* Washout. When use_washout is non-zero, the first `washout` reservoir
     * states after each reset are excluded from training, so the readout is
     * not fitted to the start-up transient: spires_train_ridge drops them
     * from the fit, spires_train_rls steps through them without updating,
     * and spires_train_online makes no update until `washout` steps have
     * passed since the last reset. Zero-initialised, it is off. */
    int    use_washout;
    size_t washout;                /* in steps (input samples) */
} spires_reservoir_config;

/* Nondeterministic seed for spires_reservoir_config.seed. Use only when a
 * different network per run is actually wanted; anything you may need to
 * reproduce should carry an explicit seed. */
uint64_t spires_random_seed(void);

/* ----------------------------
 * Lifecycle
 * ---------------------------- */
spires_status spires_reservoir_create(const spires_reservoir_config *cfg,
                                      spires_reservoir **out_r);
void          spires_reservoir_destroy(spires_reservoir *r);
/* Re-initializes every neuron. Injected faults survive a reset (failed neurons
   stay clamped and their weights stay severed); call spires_restore_reservoir
   first to get a repaired reservoir. */
spires_status spires_reservoir_reset(spires_reservoir *r);

/* ----------------------------
 * Stepping
 * ---------------------------- */
/* Step once with an input vector u_t of length num_inputs.
 * Pass NULL for zeros. No output buffer here; use state or your own output accessor.
 */
spires_status spires_step(spires_reservoir *r, const double *u_t);



/* ----------------------------
 * Running (forward inferencing)
 * ---------------------------- */
/* Run the reservoir on a series of inputs.
 * input_series: flattened [series_length x num_inputs] (for Din=1 just length=series_length)
 * Returns a newly malloc'd array of series_length * num_outputs doubles.
 * Caller must free().
 */

double *spires_run(spires_reservoir *r, const double *input_series, size_t series_length);

/* Run the reservoir on a series of inputs.
 * input_series: flattened [series_length x num_inputs] (for Din=1 just length=series_length)
 * output_buffer must hold series_length * num_outputs doubles; the size cannot
 * be checked here, so a buffer sized for one output per step overflows when
 * num_outputs > 1.
 */

spires_status spires_run_into(spires_reservoir *r, const double *input_series, size_t series_length, double *output_buffer);

/* ----------------------------
 * Training
 * ---------------------------- */
spires_status spires_train_online(spires_reservoir *r,
                                  const double *target_vec, double lr);

spires_status spires_train_ridge(spires_reservoir *r,
                                 const double *input_series,
                                 const double *target_series,
                                 size_t series_length, double lambda);

spires_status spires_train_rls(spires_reservoir *r,
                               const double *input_series,
                               const double *target_series,
                               size_t series_length,
                               double delta, double lambda);

/* Not supported for SPIRES_NEURON_FLIF_GL_LINEAR (SPIRES_ERR_INVALID_ARG). */
spires_status spires_coarse_grain(const spires_reservoir *r,
                                  double weight_threshold,
                                  spires_reservoir **out_r);

/* ----------------------------
 * State access
 * ---------------------------- */
/* Returns a newly malloc'd copy of the current neuron state (length = num_neurons).
 * Caller must free().
 */
double *spires_copy_reservoir_state(spires_reservoir *r);

/* Reads the current neuron state into a caller-provided buffer
 * (length = num_neurons). No allocation.
 */
spires_status spires_read_reservoir_state(spires_reservoir *r, double *buffer);

/* Reads the current spike state (0.0 or 1.0 per neuron) into a caller-provided
 * buffer (length = num_neurons). Call immediately after spires_step to get
 * spikes from that timestep. No allocation.
 */
spires_status spires_read_spike_state(spires_reservoir *r, double *buffer);

/* Reads what each neuron transmitted to the network on the last step into a
 * caller-provided buffer (length = num_neurons): the spike for spiking types,
 * gain*V + offset for SPIRES_NEURON_FLIF_GL_LINEAR, 0 for failed neurons.
 * No allocation.
 */
spires_status spires_read_output_state(spires_reservoir *r, double *buffer);

/* Reads the total synaptic input each neuron received on the most recent
 * spires_step: external (input_strength * W_in * u) plus recurrent
 * (W * transmitted outputs of the previous step), without the bias. This is
 * exactly the value the neuron update consumed, so feeding it to a copy of
 * the neuron reproduces that update. NaN for neurons that were failed on
 * that step, and for all neurons before the first step after creation or
 * spires_reservoir_reset. With dt < 1, the value of the last micro-step.
 * buffer_size is the buffer's size in bytes and must equal
 * num_neurons * sizeof(double); a mismatch is SPIRES_ERR_INVALID_ARG.
 * No allocation.
 */
spires_status spires_read_input_currents(const spires_reservoir *r, double *buffer,
                                         size_t buffer_size);

/* SPIRES_NEURON_FLIF_GL_LINEAR only. gain and offset have length num_neurons;
 * either may be NULL to keep its current values (defaults gain = 1,
 * offset = 0). Neuron j then transmits gain[j]*V_j + offset[j]. To match
 * eq:linfor, pass gain = gamma and offset = r - gamma .* Vbar from the golden
 * spiking run. The values are copied, and survive spires_reservoir_reset.
 * SPIRES_ERR_INVALID_ARG for other neuron types.
 */
spires_status spires_set_linear_output(spires_reservoir *r,
                                       const double *gain, const double *offset);

/* Returns a newly malloc'd copy of the recurrent weight matrix W
 * (length = num_neurons * num_neurons, row-major). Caller must free().
 */
double *spires_copy_weights(const spires_reservoir *r);

/* Reads the recurrent weight matrix W into a caller-provided buffer
 * (length = num_neurons * num_neurons, row-major). No allocation.
 */
spires_status spires_read_weights(const spires_reservoir *r, double *buffer);

/* Reads the input weight matrix W_in into a caller-provided buffer
 * (row-major: buffer[i*num_inputs + k] is the weight from input k to
 * neuron i). buffer_size is the buffer's size in bytes and must equal
 * num_neurons * num_inputs * sizeof(double); a mismatch is
 * SPIRES_ERR_INVALID_ARG.
 * input_strength is NOT read or copied: the values are the raw W_in, and
 * the reservoir applies input_strength * W_in * u, so the effective input
 * weights are input_strength times these. The caller already knows
 * input_strength from its config. Faults do not change W_in (a failed
 * neuron is simply not updated). No allocation.
 */
spires_status spires_read_input_weights(const spires_reservoir *r, double *buffer,
                                        size_t buffer_size);

/* Compute current readout y = W_out * state (+ b). 
 * Caller provides an array sized to num_outputs. */
spires_status spires_compute_output(spires_reservoir *r, double *out);

/* Returns a newly malloc'd copy of the readout layer W_out */

double *spires_copy_readout(const spires_reservoir *r);

/* Reads the readout layer W_out into a caller-provided buffer */

spires_status spires_read_readout(const spires_reservoir *r, double *buffer);

/* Compute current readout y = W_out * state (+ b). 
 * Caller provides an array sized to num_outputs. */

/* ----------------------------
 * Introspection
 * ---------------------------- */
size_t spires_num_neurons(const spires_reservoir *r);
size_t spires_num_inputs(const spires_reservoir *r);
size_t spires_num_outputs(const spires_reservoir *r);


/* --------------------------
 *  Optimizer stuff
 *  ------------------------- */

struct spires_opt_budget {
	double	data_fraction;    /* 0..1 */
	int	num_seeds;
	double	time_limit_sec;   /* 0 = no limit */
	int	_reserved_i0;
	double	_reserved_d0;
};

enum spires_metric_kind { SPIRES_METRIC_AUROC = 0, SPIRES_METRIC_AUPRC = 1 };

struct spires_opt_score {
	double	lambda_var;       /* penalty on std(metric) */
	int	metric;           /* reserved; currently ignored */
	int	_reserved_i0;
};

struct spires_opt_result {
	spires_reservoir_config  best_config;
        double                   best_log10_ridge;
	double	                 best_score;   /* mean − λ_var*std */
	double	                 metric_mean;
	double	                 metric_std;
	double	                 best_alpha;   /* best fractional order α (Caputo, GL);
	                                          NaN for models without one. best_config's
	                                          neuron_params still points to the caller's
	                                          array, which the optimizer does not modify */
};

int spires_optimize(const spires_reservoir_config *base_config,
                    const struct spires_opt_budget *budgets,
		    int num_budgets,
		    const struct spires_opt_score *score,
		    struct spires_opt_result *out,
                    const double *input_series,
		    const double *target_series,
		    size_t series_length);

/* --------------------------
 * Fault Injection
 *-----------------------------*/
/* Create after the reservoir is fully initialized: the fault system snapshots
   W at creation and restores from that snapshot. Under plasticity, restoring
   a neuron therefore puts its weights back to their values at creation,
   discarding whatever they learned since. Victims are drawn with rand_r on
   the fault system's own state (seeded by neuron_seed), independent of the
   reservoir's RNG. fault_state must be 0.0. */
spires_status spires_create_fault_system(const spires_reservoir *r, spires_fault_type fault_type, unsigned int neuron_seed, double fault_state, spires_fault_system **out_fs);
/* Returns non-OK once every neuron has already failed (nothing left to inject). */
spires_status spires_generate_fault(spires_reservoir *r, spires_fault_system *fs);
/* spires_generate_fault for a chosen neuron. SPIRES_ERR_INVALID_ARG if
   neuron_idx is out of range or has already failed. */
spires_status spires_fault_neuron(spires_reservoir *r, spires_fault_system *fs, size_t neuron_idx);
/* Undo faults: put back the severed weights and the membrane state saved when
   the neuron failed. Synaptic dynamic state (PSC traces, fractional history,
   STDP traces) is NOT restored -- a repaired neuron resumes with no
   accumulated history. Restoring an already-healthy neuron is a no-op, not
   an error. Refused (SPIRES_ERR_INVALID_ARG) after
   spires_scale_recurrent_weights. */
spires_status spires_restore_reservoir(spires_reservoir *r, spires_fault_system *fs);
spires_status spires_restore_neuron(spires_reservoir *r, spires_fault_system *fs, size_t neuron_idx);

/* Multiplies every recurrent weight by c (c > 0 and finite). On a faulted
 * reservoir the failed rows and columns are zero, so this scales exactly
 * the weights among surviving neurons. Does not change W_in, the readout,
 * neuron state or the configured spectral_radius.
 * A scaled reservoir can still be stepped, faulted and reset, but it can no
 * longer be restored: spires_restore_reservoir and spires_restore_neuron
 * return SPIRES_ERR_INVALID_ARG from then on. To get the unscaled reservoir
 * back, destroy it and create a new one from the same config and seed
 * (construction is deterministic).
 * SPIRES_ERR_INVALID_ARG for a NULL handle, c <= 0, NaN or inf, or a
 * reservoir with plasticity.
 */
spires_status spires_scale_recurrent_weights(spires_reservoir *r, double c);
void spires_destroy_fault_system(spires_fault_system *fs);


#ifdef __cplusplus
} /* extern "C" */
#endif
#endif /* SPIRES_H */

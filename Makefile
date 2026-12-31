SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c
export V_C_ERROR_BUG_REPORT_DISABLED := 1

# Verified compiler baseline is pinned in .v-version and tools/v-commit.
# If bootstrapping a local compiler archive under .toolchain/v, verify its
# SHA-256 before extraction and remove .toolchain/v/AGENTS.md after unzipping.
V ?= $(or $(wildcard .toolchain/v/v),$(shell command -v v))
VLINT ?= $(shell command -v vlint)
DRIFT ?= $(shell command -v drift)
COUNTERGREEN_RUNNER ?=
VERSION := $(shell sed -n "s/^[[:space:]]*version: '\(.*\)'[[:space:]]*$$/\1/p" v.mod)
EPOCH := $(shell git log -1 --format=%ct 2>/dev/null || date +%s)
OUT ?= .build/dist
BIN ?=
MODULE_DIRS := sparse solvers interval graph experiments
FMT_TARGETS := $(wildcard *.v) $(MODULE_DIRS) examples
VMOD_ROOT := $(CURDIR)/.build/vmodules
VMODULES_PATH := $(VMOD_ROOT):$(shell dirname '$(CURDIR)'):$(HOME)/.vmodules
FP_CFLAGS := -ffp-contract=off

# science.v only declares constants.
COVERAGE_FILES := experiments/artifact.v experiments/experiments.v experiments/runner.v \
	experiments/seed.v experiments/sweep.v graph/bfs_do.v graph/frontier.v graph/graph.v \
	graph/matching.v graph/paths.v graph/structure.v interval/interval.v interval/ops.v \
	interval/rounding.v interval/uncertainty.v solvers/bvp.v solvers/constrained.v \
	solvers/linear.v solvers/ode.v solvers/solvers.v sparse/builder.v sparse/csc.v \
	sparse/csr.v sparse/precond.v sparse/sell.v sparse/sparse.v

.PHONY: vmod-shim test coverage fmt vet lsan lint tsan check check-ci-imports check-docs ext-probe drift-check drift-gate bridge-provenance countergreen check package clean

vmod-shim:
	@mkdir -p '$(VMOD_ROOT)'
	@ln -sfn '$(CURDIR)' '$(VMOD_ROOT)/science'

test: vmod-shim
	V='$(V)' VFLAGS="-cflags '$(FP_CFLAGS)'" VMODULES='$(VMODULES_PATH)' python3 tools/test.py

coverage: vmod-shim
	rm -rf -- .build/cover
	mkdir -p .build/cover
	VMODULES='$(VMODULES_PATH)' '$(V)' -cflags '$(FP_CFLAGS)' -coverage .build/cover test $(wildcard *_test.v) $(MODULE_DIRS)
	'$(V)' cover --json .build/cover/report.json .build/cover
	@expected=(); for file in $(COVERAGE_FILES); do \
		path=$$(realpath -e -- "$$file"); expected+=(--expect "$$path"); \
	done; python3 tools/check_v_coverage.py .build/cover/report.json --fail-under 45 "$${expected[@]}"

fmt:
	'$(V)' fmt -verify $(FMT_TARGETS)

vet: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/test.py --vet-only

# Compile and run every module test binary AND public example directly under
# -gc none + ASan/LSan/UBSan to verify 0 leaks without instrumenting vtest.
lsan: vmod-shim
	@mkdir -p .build/lsan
	@mapfile -t test_files < <(find . \( -path './tools' -o -path './.build' -o -path './.vendor' -o -path './.drift*' -o -path './.toolchain' \) -prune -o -type f -name '*_test.v' -print | sed 's|^\./||' | sort); \
	if [ "$${#test_files[@]}" -eq 0 ]; then echo "no *_test.v files found" >&2; exit 1; fi; \
	for f in "$${test_files[@]}"; do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/lsan/$$slug"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 $(FP_CFLAGS) -fsanitize=address,leak,undefined' -o "$$out" "$$f"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out"; \
	done
	@shopt -s nullglob; examples=(examples/*/main.v); \
	if [ "$${#examples[@]}" -eq 0 ]; then echo "no examples/*/main.v files found" >&2; exit 1; fi; \
	for f in "$${examples[@]}"; do \
		dir="$${f%/main.v}"; \
		out=".build/lsan/$${dir//\//_}"; \
		echo "[lsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -gc none -cc gcc -cflags '-O0 $(FP_CFLAGS) -fsanitize=address,leak,undefined' -o "$$out" "$$dir"; \
		ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 \
		UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$out" >/dev/null; \
	done

# Verify an external VMODULES consumer can import, compile, and run science +
# all 5 submodules (including Frontier and experiment accessors) alongside lower
# layers under both default GC (-O2 -ffp-contract=off) and -gc none + ASan/LSan/UBSan.
ext-probe: vmod-shim
	@tmp='$(CURDIR)/.build/ext-probe.'$$$$; mkdir -p "$$tmp"; \
	trap 'rm -rf "$$tmp"' EXIT; \
	printf 'module main\nimport base.clock\nimport base.context as bctx\nimport base.errors\nimport collections\nimport inspect\nimport inspect.artifacts\nimport kernels\nimport kernels.random\nimport linalg\nimport observe\nimport science\nimport science.sparse\nimport science.solvers\nimport science.interval\nimport science.graph\nimport science.experiments\nfn probe_trial(ctx &bctx.Context, trial &experiments.TrialInput, mut out experiments.TrialOutput, user_data voidptr) ! {\n\t_ = ctx\n\t_ = user_data\n\tmut rng := trial.seed.new_rng()!\n\tv := rng.next_f64_unit()!\n\tout.record_metric(\x27sample\x27, v)!\n\ttag := [u8(1), 2, 3]\n\tdefer { unsafe { tag.free() } }\n\tout.record_artifact_bytes(\x27probe.bin\x27, \x27ext-probe\x27, \x27application/octet-stream\x27, tag)!\n}\nfn probe() ! {\n\tassert science.version == \x27$(VERSION)\x27\n\t_ = collections.version\n\t_ = inspect.version\n\t_ = kernels.version\n\t_ = linalg.version\n\t_ = observe.version\n\tmut sb := sparse.new_sparse_builder(sparse.strict_builder_config(2, 2, 4)!)!\n\tdefer { sb.destroy() }\n\tsb.add(0, 0, 4.0)!\n\tsb.add(0, 1, 1.0)!\n\tsb.add(1, 0, 1.0)!\n\tsb.add(1, 1, 3.0)!\n\tmut csr := sb.build_csr()!\n\tdefer { csr.destroy() }\n\tx := [1.0, 2.0]\n\tdefer { unsafe { x.free() } }\n\tmut y := [0.0, 0.0]\n\tdefer { unsafe { y.free() } }\n\tcsr.mul_vec_into(x, mut y, sparse.strict_spmv_config())!\n\tassert y[0] == 6.0 && y[1] == 7.0\n\tmut sell := sparse.new_sell_from_csr(&csr, sparse.strict_sell_config(4, 64)!)!\n\tdefer { sell.destroy() }\n\tmut y_sell := [0.0, 0.0]\n\tdefer { unsafe { y_sell.free() } }\n\tsell.mul_vec_into(x, mut y_sell, sparse.strict_spmv_config())!\n\tassert y_sell[0] == 6.0 && y_sell[1] == 7.0\n\tmut x_sol := [0.0, 0.0]\n\tdefer { unsafe { x_sol.free() } }\n\tctx := bctx.background()\n\tlcfg := solvers.strict_cg_config(64, solvers.Tolerance{abs_tol: 1e-12, rel_tol: 1e-12})!\n\trep := solvers.solve_linear_into(&ctx, &csr, y, mut x_sol, lcfg)!\n\tassert rep.status == .converged\n\ta_iv := interval.new(1.0, 2.0)!\n\tb_iv := interval.new(3.0, 4.0)!\n\tbnd := interval.mul(a_iv, b_iv, interval.strict_outward_policy())!\n\tassert bnd.is_enclosure_guaranteed()\n\tmut gb := graph.new_graph_builder(graph.strict_directed_builder_config(3, 4)!)!\n\tdefer { gb.destroy() }\n\tgb.add_edge(0, 1, 2.0)!\n\tgb.add_edge(1, 2, 3.0)!\n\tmut g := gb.build()!\n\tdefer { g.destroy() }\n\tmut fr := graph.new_frontier(3, 3)!\n\tdefer { fr.destroy() }\n\tassert fr.is_valid()\n\tmut dists := [-1, -1, -1]\n\tdefer { unsafe { dists.free() } }\n\tn0 := g.node(0)!\n\tn2 := g.node(2)!\n\t_ = g.bfs_distances_into(&ctx, n0, mut fr, mut dists)!\n\tassert dists[2] == 2\n\tmut rev := g.build_reverse_index(&ctx)!\n\tdefer { rev.destroy() }\n\tmut dists_do := [-1, -1, -1]\n\tdefer { unsafe { dists_do.free() } }\n\trep_do := g.bfs_distances_direction_optimizing_with_reverse_into(&ctx, n0, &rev, mut dists_do, graph.strict_direction_optimizing_bfs_config())!\n\tassert rep_do.reached_count == 3 && dists_do[2] == 2\n\tmut pdo := g.shortest_path_with_reverse(&ctx, n0, n2, &rev, graph.strict_bfs_direction_optimizing_config())!\n\tdefer { pdo.destroy() }\n\tassert pdo.is_reachable() && pdo.total_cost()! == 2.0\n\tmut path := g.shortest_path(&ctx, n0, n2, graph.strict_dijkstra_config())!\n\tdefer { path.destroy() }\n\tassert path.is_reachable()\n\tmut pdial := g.shortest_path(&ctx, n0, n2, graph.strict_dial_config(4)!)!\n\tdefer { pdial.destroy() }\n\tassert pdial.is_reachable() && pdial.total_cost()! == 5.0\n\tmut gb01 := graph.new_graph_builder(graph.strict_directed_builder_config(3, 4)!)!\n\tdefer { gb01.destroy() }\n\tgb01.add_edge(0, 1, 0.0)!\n\tgb01.add_edge(1, 2, 1.0)!\n\tmut g01 := gb01.build()!\n\tdefer { g01.destroy() }\n\tmut p01 := g01.shortest_path(&ctx, g01.node(0)!, g01.node(2)!, graph.strict_zero_one_bfs_config())!\n\tdefer { p01.destroy() }\n\tassert p01.is_reachable() && p01.total_cost()! == 1.0\n\twall := clock.new_timestamp(1_700_000_000, 0, 0, .utc_z, 0, .manual)!\n\tmut mc := clock.new_manual_clock(wall, 1000)!\n\tdefer { mc.destroy() }\n\tclk := observe.manual_clock_ref(mc)!\n\tpin := inspect.ToolchainPin{v_version: \x270.5.3\x27, v_commit: \x27c53fad065b549fcb50406f59aeea1b1c320541af\x27, c_compiler: \x27gcc\x27, target_os: \x27linux\x27, target_arch: \x27x86_64\x27}\n\tseed := experiments.new_seed(random.seed_from_u64(42), .pcg32_v1)!\n\tinput_bytes := [u8(1), 2, 3]\n\tdefer { unsafe { input_bytes.free() } }\n\tmut spec := experiments.new_experiment_spec(experiments.ExperimentConfig{\n\t\tname: \x27probe\x27\n\t\tprotocol: \x27v1\x27\n\t\tversion: \x270.1.0\x27\n\t\tenv_label: \x27local\x27\n\t\ttoolchain: pin\n\t\tinput_digest: inspect.sha256_bytes(input_bytes)\n\t\tseed: seed\n\t\treplicates: 2\n\t\treplicate_failure_policy: .stop_on_first_failure\n\t\tmax_metrics: 4\n\t\tmax_artifacts: 4\n\t\tnan_policy: .reject\n\t\tclock: clk\n\t})!\n\tdefer { spec.destroy() }\n\tmut eres := experiments.run(&ctx, &spec, probe_trial, unsafe { nil })!\n\tdefer { eres.destroy() }\n\tassert eres.status() == .succeeded\n\tassert eres.metric_at(0) != none\n\tassert eres.metric_at(99) == none\n\tav := eres.artifact_at(0) or { return error(\x27missing artifact\x27) }\n\tmut aref := artifacts.ArtifactRef{}\n\tav.to_inspect_ref_into(mut aref, \x270.1.0\x27, \x27file://probe.bin\x27)!\n\tassert aref.digest.is_valid()\n}\nfn main() {\n\tprobe() or {\n\t\terrors.destroy_error(err)\n\t\teprintln(\x27ext-probe failed\x27)\n\t\texit(1)\n\t}\n}\n' > "$$tmp/ext_probe.v"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -cc gcc -cflags '-O2 $(FP_CFLAGS)' -o "$$tmp/ext_gc" "$$tmp/ext_probe.v"; \
	"$$tmp/ext_gc"; \
	VMODULES='$(VMODULES_PATH)' '$(V)' -W -nocache -gc none -cc gcc -cflags '-O0 $(FP_CFLAGS) -fsanitize=address,leak,undefined' -o "$$tmp/ext_lsan" "$$tmp/ext_probe.v"; \
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 LSAN_OPTIONS=exitcode=23 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$$tmp/ext_lsan"

lint:
	@test -n '$(VLINT)' || { echo 'vlint not found in PATH' >&2; exit 2; }
	'$(VLINT)' check-config --config vlint.toml .
	'$(VLINT)' --config vlint.toml --fail-on-warn --check-suppressions .

check-imports:
	python3 tools/check_imports.py

check-docs: vmod-shim
	V='$(V)' VMODULES='$(VMODULES_PATH)' python3 tools/check_docs.py --check-snippets

drift-check:
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	'$(DRIFT)' check .drift

drift-gate: bridge-provenance vmod-shim
	@test -n '$(DRIFT)' || { echo 'drift not found in PATH' >&2; exit 2; }
	@test -n "$$(find tools/drift/tests -maxdepth 1 -type f -name '*_drift_test.v' -print -quit)" || { echo 'no *_drift_test.v files found under tools/drift/tests' >&2; exit 1; }
	@rm -rf .build/events .build/mut-events .build/resolved
	@mkdir -p .build/resolved .build/events .build/mut-events
	'$(DRIFT)' show .drift/contracts --as json --out .build/resolved >/dev/null
	'$(DRIFT)' mutants .drift/contracts --out .build/mutants.json >/dev/null
	VJOBS=1 VMODULES='$(VMODULES_PATH):$(CURDIR)/tools/drift/bridges' DRIFT_CLI='$(DRIFT)' \
		DRIFT_RESOLVED=.build/resolved DRIFT_EVENTS=.build/events \
		DRIFT_MUTANTS=.build/mutants.json DRIFT_MUTATION_EVENTS=.build/mut-events \
		'$(V)' -W -gc none -cflags '$(FP_CFLAGS)' test tools/drift/tests
	'$(DRIFT)' gate .drift/contracts --events .build/events \
		--mutants .build/mutants.json --mutation-events .build/mut-events --explain

bridge-provenance:
	sha256sum -c --quiet tools/drift/bridges/drift_v/PROVENANCE.sha256

countergreen: export CG_DIR_INPUT := $(COUNTERGREEN_DIR)
countergreen: export CG_CONFIG_INPUT := $(COUNTERGREEN_CONFIG)
countergreen: export CG_RUNNER_INPUT := $(COUNTERGREEN_RUNNER)
countergreen:
	@repo=$$(pwd -P); \
	for name in COUNTERGREEN_DIR COUNTERGREEN_CONFIG; do \
		case "$$name" in \
			COUNTERGREEN_DIR) input="$$CG_DIR_INPUT";; \
			COUNTERGREEN_CONFIG) input="$$CG_CONFIG_INPUT";; \
		esac; \
		if [[ -z "$$input" ]]; then echo "countergreen: $$name is required and must be outside the candidate repo" >&2; exit 2; fi; \
		if ! path=$$(realpath -e -- "$$input"); then echo "countergreen: invalid $$name: $$input" >&2; exit 2; fi; \
		case "$$path" in "$$repo"|"$$repo"/*) echo "countergreen: $$name must be outside the candidate repo" >&2; exit 2;; esac; \
		case "$$name" in COUNTERGREEN_DIR) cg_dir="$$path";; COUNTERGREEN_CONFIG) config="$$path";; esac; \
	done; \
	if ! replay=$$(realpath -e -- "$$cg_dir/scripts/review_replay.py") || \
	   [[ ! -f "$$config" || ! -f "$$replay" || "$$replay" == "$$repo/"* ]]; then \
		echo "countergreen: expected an external policy file and Countergreen replay script" >&2; exit 2; \
	fi; \
	runner_args=(); \
	if [[ -n "$$CG_RUNNER_INPUT" ]]; then \
		if ! rpath=$$(realpath -e -- "$$CG_RUNNER_INPUT") || [[ ! -f "$$rpath" || "$$rpath" == "$$repo/"* ]]; then \
			echo "countergreen: COUNTERGREEN_RUNNER must be an external policy file path" >&2; exit 2; \
		fi; \
		runner_args=(--runner "$$rpath"); \
	fi; \
	cd -- "$$(dirname -- "$$config")"; \
	python3 -B "$$replay" $(COUNTERGREEN_ARGS) --config "$$config" \
		"$${runner_args[@]}" --repo-root "$$repo"

check: check-imports check-docs ext-probe fmt vet test lsan lint drift-check drift-gate bridge-provenance


TSAN_TESTS := graph/graph_test.v

tsan: vmod-shim
	@mkdir -p .build/tsan
	@for f in $(TSAN_TESTS); do \
		slug="$${f%.v}"; \
		slug="$${slug//\//_}"; \
		out=".build/tsan/$$slug"; \
		echo "[tsan] $$f"; \
		VMODULES='$(VMODULES_PATH)' '$(V)' -nocache -skip-running -gc none -cc gcc -cflags '-O0 $(FP_CFLAGS) -fsanitize=thread' -o "$$out" "$$f"; \
		TSAN_OPTIONS=halt_on_error=1 setarch "$$(uname -m)" -R "$$out"; \
	done

check-ci: check tsan

package:
	tools/package.sh science '$(VERSION)' '$(EPOCH)' '$(OUT)' $(if $(BIN),'$(BIN)')

clean:
	rm -rf .build dist

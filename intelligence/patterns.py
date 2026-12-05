"""General-purpose Python-to-Go migration pattern knowledge base for SIE retrieval."""

from __future__ import annotations

from adapters.base import MigrationPattern


def get_python_to_go_patterns() -> list[MigrationPattern]:
    """Return general Python-to-Go idiom patterns (domain-agnostic)."""
    return [
        MigrationPattern(
            pattern_id="go-http-server",
            title="HTTP Server & Request Routing",
            category="http",
            source_language="python",
            target_language="go",
            description=(
                "Migrate Python WSGI/Werkzeug/Flask/Gunicorn/http.server handlers "
                "to Go net/http ServeMux handlers with explicit query parsing and status codes."
            ),
            source_indicators=("werkzeug", "flask", "fastapi", "gunicorn", "http.server", "Response", "Request"),
            guidance=(
                "Replace WSGI/Werkzeug routing maps and Gunicorn wrappers with standard "
                "net/http.NewServeMux() handlers, explicit http.ResponseWriter status/headers, "
                "and graceful shutdown via http.Server."
            ),
            target_example=(
                "mux := http.NewServeMux()\n"
                "mux.HandleFunc(\"/metrics\", metricsHandler)\n"
                "mux.HandleFunc(\"/\", indexHandler)\n"
                "srv := &http.Server{Addr: addr, Handler: mux}"
            ),
        ),
        MigrationPattern(
            pattern_id="go-http-rest-client",
            title="HTTP REST Client & JSON Decoding",
            category="http-client",
            source_language="python",
            target_language="go",
            description=(
                "Migrate Python requests, urllib, or REST SDK wrapper clients into "
                "typed Go net/http.Client structs with context.Context and encoding/json."
            ),
            source_indicators=("requests", "urllib", "httpx", "aiohttp", "Session", "json.loads"),
            guidance=(
                "Define a Client struct holding *http.Client, baseURL, auth headers/TLS config, "
                "and typed response structs using encoding/json tags. Propagate context.Context "
                "and check resp.StatusCode explicitly."
            ),
            target_example=(
                "req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)\n"
                "resp, err := c.httpClient.Do(req)\n"
                "if err != nil { return err }\n"
                "defer resp.Body.Close()"
            ),
        ),
        MigrationPattern(
            pattern_id="go-prometheus-collector",
            title="Prometheus Custom Collector & Metrics Registry",
            category="metrics",
            source_language="python",
            target_language="go",
            description=(
                "Translate Python prometheus_client Collector classes, GaugeMetricFamily, "
                "CounterMetricFamily, Summary, and generate_latest into Go client_golang."
            ),
            source_indicators=(
                "prometheus_client",
                "GaugeMetricFamily",
                "CounterMetricFamily",
                "Collector",
                "Summary",
                "Counter",
                "generate_latest",
                "add_metric",
            ),
            guidance=(
                "Implement prometheus.Collector with Describe(ch chan<- *prometheus.Desc) and "
                "Collect(ch chan<- prometheus.Metric). Emit metrics via prometheus.MustNewConstMetric "
                "and serve /metrics with promhttp.HandlerFor(reg, promhttp.HandlerOpts{})."
            ),
            target_example=(
                "func (c *CustomCollector) Describe(ch chan<- *prometheus.Desc) {\n"
                "    ch <- c.upDesc\n"
                "}\n"
                "func (c *CustomCollector) Collect(ch chan<- prometheus.Metric) {\n"
                "    ch <- prometheus.MustNewConstMetric(c.upDesc, prometheus.GaugeValue, 1)\n"
                "}"
            ),
        ),
        MigrationPattern(
            pattern_id="go-cli-entrypoint",
            title="CLI Flags & Executable Entrypoint",
            category="cli",
            source_language="python",
            target_language="go",
            description=(
                "Convert Python __main__.py, argparse.ArgumentParser, or click commands "
                "into a Go cmd/<app>/main.go entrypoint using flag and os.Getenv."
            ),
            source_indicators=("argparse", "ArgumentParser", "add_argument", "parse_args", "click", "__main__"),
            guidance=(
                "Create main() in package main using the standard flag package with environment "
                "variable fallbacks, explicit exit codes via os.Exit(1) on fatal errors, and "
                "structured configuration wiring."
            ),
            target_example=(
                "configPath := flag.String(\"config.file\", \"config.yml\", \"Path to config YAML\")\n"
                "listenAddr := flag.String(\"web.listen-address\", \":9221\", \"Listen address\")\n"
                "flag.Parse()"
            ),
        ),
        MigrationPattern(
            pattern_id="go-yaml-config",
            title="YAML & Environment Configuration Structs",
            category="config",
            source_language="python",
            target_language="go",
            description=(
                "Replace dynamic Python dicts loaded from yaml.safe_load, json, or os.environ "
                "with strongly-typed Go configuration structs and validation."
            ),
            source_indicators=("yaml", "safe_load", "configparser", "os.environ", "os.getenv", "TypedDict"),
            guidance=(
                "Define Go structs with `yaml:\"...\"` tags using gopkg.in/yaml.v3, provide "
                "LoadConfigFromFile and LoadConfigFromEnv helpers, and validate required fields "
                "returning explicit errors."
            ),
            target_example=(
                "type ModuleConfig struct {\n"
                "    User     string `yaml:\"user\"`\n"
                "    Password string `yaml:\"password\"`\n"
                "    VerifySSL bool  `yaml:\"verify_ssl\"`\n"
                "}"
            ),
        ),
        MigrationPattern(
            pattern_id="go-error-handling",
            title="Exceptions to Explicit Go Errors",
            category="errors",
            source_language="python",
            target_language="go",
            description=(
                "Translate Python try/except blocks, custom Exception classes, and raise "
                "statements into idiomatic Go error returns and wrapped sentinel errors."
            ),
            source_indicators=("try_except", "raises", "Exception", "ValueError", "RuntimeError", "traceback"),
            guidance=(
                "Return `(T, error)` instead of raising exceptions. Replace custom exception "
                "subclasses with sentinel errors (`errors.New`) or custom error structs "
                "implementing `Error() string`, and wrap context with `fmt.Errorf(\"...: %w\", err)`."
            ),
            target_example=(
                "var ErrInvalidConfig = errors.New(\"invalid configuration\")\n"
                "if cfg.Host == \"\" {\n"
                "    return fmt.Errorf(\"%w: missing host\", ErrInvalidConfig)\n"
                "}"
            ),
        ),
        MigrationPattern(
            pattern_id="go-structs-interfaces",
            title="Python Classes & Inheritance to Go Structs & Interfaces",
            category="oop",
            source_language="python",
            target_language="go",
            description=(
                "Refactor Python classes, mixins, ABCs, and Protocols into cohesive Go "
                "structs, constructor functions, and small consumer-side interfaces."
            ),
            source_indicators=("Protocol", "ABC", "class", "dataclass", "__init__", "super()"),
            guidance=(
                "Replace class inheritance with struct composition/embedding and Go interfaces "
                "satisfied implicitly. Provide `NewTypeName(...) *TypeName` constructors and "
                "value/pointer receiver methods."
            ),
            target_example=(
                "type Collector interface {\n"
                "    Collect(ctx context.Context) ([]MetricSample, error)\n"
                "}\n"
                "type NodeCollector struct { client Client }\n"
                "func NewNodeCollector(c Client) *NodeCollector { return &NodeCollector{client: c} }"
            ),
        ),
        MigrationPattern(
            pattern_id="go-generators-concurrency",
            title="Generators, Iterators & Async to Slices or Goroutines",
            category="concurrency",
            source_language="python",
            target_language="go",
            description=(
                "Convert Python yield generators, itertools chains, and asyncio coroutines "
                "into Go slices, channels, or errgroup/WaitGroup concurrent workers."
            ),
            source_indicators=("generators", "yield", "itertools", "async_constructs", "asyncio", "await"),
            guidance=(
                "For finite collections (like metric families or paginated results), return a "
                "slice `([]T, error)` for simplicity. For concurrent fan-out scraping, use "
                "goroutines with `sync.WaitGroup` and `context.Context`."
            ),
            target_example=(
                "var wg sync.WaitGroup\n"
                "for _, item := range items {\n"
                "    wg.Add(1)\n"
                "    go func(it Item) { defer wg.Done(); process(it) }(item)\n"
                "}\n"
                "wg.Wait()"
            ),
        ),
        MigrationPattern(
            pattern_id="go-structured-logging",
            title="Python Logging to Go log/slog",
            category="logging",
            source_language="python",
            target_language="go",
            description=(
                "Migrate Python standard library logging.getLogger calls to Go's "
                "standard log/slog structured logger."
            ),
            source_indicators=("logging", "getLogger", "basicConfig", "info", "warning", "error"),
            guidance=(
                "Use `log/slog` (`slog.Info`, `slog.Warn`, `slog.Error`) with structured key-value "
                "attributes instead of string-formatted Python logger calls."
            ),
            target_example=(
                "slog.Error(\"scrape failed\", \"target\", target, \"err\", err)"
            ),
        ),
        MigrationPattern(
            pattern_id="go-testing-httptest",
            title="Unit & HTTP Fixture Testing in Go",
            category="testing",
            source_language="python",
            target_language="go",
            description=(
                "Translate Python pytest/unittest suites and mocked HTTP responses into "
                "table-driven Go tests using standard testing and net/http/httptest."
            ),
            source_indicators=("pytest", "unittest", "mock", "httptest", "test_"),
            guidance=(
                "Write table-driven `Test...` functions in `*_test.go` files and use "
                "`httptest.NewServer` to replay JSON/YAML fixtures identically across Python "
                "and Go implementations."
            ),
            target_example=(
                "srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {\n"
                "    w.Header().Set(\"Content-Type\", \"application/json\")\n"
                "    _, _ = w.Write(fixtureJSON)\n"
                "}))\n"
                "defer srv.Close()"
            ),
        ),
    ]

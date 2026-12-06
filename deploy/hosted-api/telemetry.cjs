'use strict';
// Manual, allowlisted telemetry: no HTTP auto-instrumentation, payloads, paths,
// credentials, caller baggage, exception messages or source fingerprints.
const noop = { start: () => null, finish: () => {}, limited: () => {}, shutdown: async () => {} };
function startTelemetry({ enabled = process.env.OTEL_ENABLED === '1',
  endpoint = process.env.OTEL_EXPORTER_OTLP_ENDPOINT,
  sampleRatio = 0.1, revision = process.env.ENTROLY_REVISION || 'local' } = {}) {
  if (!enabled) return noop;
  const target = new URL(endpoint);
  if (!['http:', 'https:'].includes(target.protocol)) throw new Error('Invalid OTLP endpoint');
  const { trace, metrics, logs, context, SpanStatusCode } = require('@opentelemetry/api');
  const { NodeSDK } = require('@opentelemetry/sdk-node');
  const { resourceFromAttributes } = require('@opentelemetry/resources');
  const { BatchSpanProcessor, TraceIdRatioBasedSampler } = require('@opentelemetry/sdk-trace');
  const { PeriodicExportingMetricReader } = require('@opentelemetry/sdk-metrics');
  const { BatchLogRecordProcessor } = require('@opentelemetry/sdk-logs');
  const { OTLPTraceExporter } = require('@opentelemetry/exporter-trace-otlp-http');
  const { OTLPMetricExporter } = require('@opentelemetry/exporter-metrics-otlp-http');
  const { OTLPLogExporter } = require('@opentelemetry/exporter-logs-otlp-http');
  const exporterOptions = signal => ({ url: `${target.href.replace(/\/$/, '')}/v1/${signal}`, timeoutMillis: 1000 });
  const sdk = new NodeSDK({
    autoDetectResources: false,
    resource: resourceFromAttributes({ 'service.name': 'entroly-api', 'service.version': revision,
      'service.instance.id': process.env.POD_NAME || `local-${process.pid}`,
      'deployment.environment.name': process.env.ENTROLY_ENVIRONMENT || 'development' }),
    sampler: new TraceIdRatioBasedSampler(sampleRatio),
    spanProcessors: [new BatchSpanProcessor({ exporter: new OTLPTraceExporter(exporterOptions('traces')),
      maxQueueSize: 512, maxExportBatchSize: 128, scheduledDelayMillis: 1000 })],
    metricReaders: [new PeriodicExportingMetricReader({ exporter: new OTLPMetricExporter(exporterOptions('metrics')),
      exportIntervalMillis: 10000, exportTimeoutMillis: 2000 })],
    logRecordProcessors: [new BatchLogRecordProcessor({ exporter: new OTLPLogExporter(exporterOptions('logs')),
      maxQueueSize: 512, maxExportBatchSize: 128, scheduledDelayMillis: 1000 })],
    instrumentations: [],
  });
  sdk.start();
  const tracer = trace.getTracer('entroly-hosted-api');
  const meter = metrics.getMeter('entroly-hosted-api');
  const logger = logs.getLogger('entroly-hosted-api');
  const requests = meter.createCounter('entroly.otel.requests');
  const duration = meter.createHistogram('entroly.otel.duration', { unit: 's' });
  const limited = meter.createCounter('entroly.otel.rate_limited');
  return {
    start: () => tracer.startSpan('POST /v1/optimize'),
    finish(span, status, seconds) {
      const attributes = { 'http.request.method': 'POST', 'http.route': '/v1/optimize', 'http.response.status_code': status };
      span.setAttributes(attributes);
      if (status >= 500) span.setStatus({ code: SpanStatusCode.ERROR });
      requests.add(1, { status: String(status) }); duration.record(seconds, { status: String(status) });
      context.with(trace.setSpan(context.active(), span), () => logger.emit({
        severityNumber: status >= 500 ? 17 : 9,
        body: 'optimization_completed', attributes: { ...attributes, duration_seconds: seconds },
      }));
      span.end();
    },
    limited: () => limited.add(1),
    shutdown: () => sdk.shutdown().catch(() => {}),
  };
}
module.exports = { startTelemetry, noop };

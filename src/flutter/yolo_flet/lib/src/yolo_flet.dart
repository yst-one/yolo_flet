import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:flet/flet.dart';
import 'package:flutter/foundation.dart';
import 'package:ultralytics_yolo/ultralytics_yolo.dart';

class YoloService extends FletService {
  YoloService({required super.control});

  DataChannel? _frames;
  StreamSubscription<Uint8List>? _framesSub;
  Future<YOLO>? _model;
  YOLO? _yolo;

  // Latest-frame-wins queue for the dedicated DataChannel.
  Uint8List? _pendingPacket;
  int _pendingAtUs = 0;
  bool _processing = false;

  String? _activeSrc;
  String? _activeTask;
  bool? _activeUseGpu;
  bool _loaded = false;
  String? _loadError;

  double _confidenceThreshold = 0.25;
  double _iouThreshold = 0.5;
  int _numItemsThreshold = 30;

  @override
  void init() {
    super.init(); // keep init() synchronous: Flet doesn't await it
    control.addInvokeMethodListener(_invokeMethod);
    _readProperties();
    _reloadModel();

    // No BuildContext needed: control.backend is the same FletBackend
    // that FletBackend.of(context) returns.
    final frames = _frames = control.backend.openDataChannel();
    _framesSub = frames.messages.listen(_onFrame);
    control.triggerEvent("data_channel_open", {
      "channel_name": "frames",
      "channel_id": frames.id,
    });
  }

  @override
  void update() {
    super.update();
    _readProperties();
    _yolo?.numItemsThreshold = _numItemsThreshold;
    final src = control.get<String>("src") ?? "yolo26n";
    final task = control.get<String>("task");
    final useGpu = control.get<bool>("use_gpu", true) ?? true;
    if (src != _activeSrc || task != _activeTask || useGpu != _activeUseGpu) {
      _reloadModel(src: src, task: task, useGpu: useGpu);
    }
  }

  void _readProperties() {
    _confidenceThreshold = control.get<double>("confidence_threshold", 0.25) ?? 0.25;
    _iouThreshold = control.get<double>("iou_threshold", 0.5) ?? 0.5;
    _numItemsThreshold = control.get<num>("num_items_threshold", 30)?.toInt() ?? 30;
  }

  @override
  void dispose() {
    control.removeInvokeMethodListener(_invokeMethod);
    _framesSub?.cancel();
    _frames?.close();
    _pendingPacket = null;
    _pendingAtUs = 0;
    final yolo = _yolo;
    _yolo = null;
    unawaited(yolo?.dispose());
    super.dispose();
  }

  /// Resolves asset names through Flet's assets directory, while passing
  /// official model IDs, URLs, absolute paths and internal:// through untouched.
  String _resolveModelPath(String src) {
    final trimmed = src.trim();
    if (trimmed.isEmpty) throw ArgumentError("src is not set");
    final lower = trimmed.toLowerCase();
    final isAbsolute = trimmed.startsWith('/') ||
        trimmed.startsWith(r'\') ||
        RegExp(r'^[A-Za-z]:[\\/]').hasMatch(trimmed);
    if (lower.startsWith('http://') ||
        lower.startsWith('https://') ||
        lower.startsWith('internal://') ||
        isAbsolute ||
        YOLO.officialModels().contains(trimmed)) {
      return trimmed;
    }
    final asset = control.backend.getAssetSource(trimmed);
    debugPrint("YoloService: resolved '$trimmed' -> ${asset.path}");
    return asset.path;
  }

  YOLOTask? _parseTask(String? name) {
    if (name == null || name.isEmpty) return null;
    for (final task in YOLOTask.values) {
      if (task.name == name) return task;
    }
    throw ArgumentError("Unsupported YOLO task: $name");
  }

  Future<void> _reloadModel({
    String? src,
    String? task,
    bool? useGpu,
  }) async {
    final targetSrc = src ?? control.get<String>("src") ?? 'yolo26n';
    final targetTask = task ?? control.get<String>("task");
    final targetUseGpu = useGpu ?? control.get<bool>("use_gpu", true) ?? true;

    final previous = _yolo;
    _yolo = null;
    _loaded = false;
    _loadError = null;
    if (previous != null) {
      unawaited(previous.dispose());
    }

    final loading = _createModel(targetSrc, targetTask, targetUseGpu);
    _model = loading;
    try {
      final yolo = await loading;
      if (!identical(_model, loading)) {
        await yolo.dispose();
        return;
      }
      _yolo = yolo;
      _activeSrc = targetSrc;
      _activeTask = targetTask;
      _activeUseGpu = targetUseGpu;
      _loaded = true;
      control.triggerEvent("model_load", {
        "src": targetSrc,
        "task": yolo.resolvedTask?.name,
      });
    } catch (e) {
      if (!identical(_model, loading)) return;
      _loadError = "$e";
      debugPrint("YoloService: model load failed: $e");
      control.triggerEvent("model_error", {
        "src": targetSrc,
        "error": "$e",
      });
    }
  }

  Future<YOLO> _createModel(String src, String? taskName, bool useGpu) async {
    final yolo = YOLO(
      modelPath: _resolveModelPath(src),
      task: _parseTask(taskName),
      useGpu: useGpu,
      numItemsThreshold: _numItemsThreshold,
    );
    try {
      final ok = await yolo.loadModel();
      if (!ok) throw StateError("Failed to load model '$src'");
      return yolo;
    } catch (e) {
      await yolo.dispose();
      rethrow;
    }
  }

  Future<YOLO> _requireModel() async {
    final model = _model;
    if (model == null) {
      throw StateError("YoloService is not initialized");
    }
    try {
      return await model;
    } catch (e) {
      throw StateError("Model '${_activeSrc ?? control.get<String>("src")}' "
          "is not loaded: ${_loadError ?? e}");
    }
  }

  static double _num(Map<dynamic, dynamic> map, List<String> keys,
      [double fallback = 0]) {
    for (final key in keys) {
      final v = map[key];
      if (v is num) return v.toDouble();
    }
    return fallback;
  }

  /// Normalizes a native box/detection map into the flat DetectionResult schema.
  /// Reads directly from the native map without cloning it (hot path per frame).
  static Map<String, dynamic> _normalizeBox(dynamic raw) {
    if (raw is! Map) return <String, dynamic>{};
    final box = raw as Map<dynamic, dynamic>;
    final bounding = box['boundingBox'] is Map
        ? box['boundingBox'] as Map<dynamic, dynamic>
        : box;
    final normalized = box['normalizedBox'] is Map
        ? box['normalizedBox'] as Map<dynamic, dynamic>
        : box;

    final x1 = _num(bounding, const ['x1', 'left']);
    final y1 = _num(bounding, const ['y1', 'top']);
    final x2 = _num(bounding, const ['x2', 'right']);
    final y2 = _num(bounding, const ['y2', 'bottom']);

    final className = (box['className'] ??
            box['class_name'] ??
            box['class'] ??
            box['label'] ??
            box['name'] ??
            '')
        .toString();

    return {
      'x1': x1,
      'y1': y1,
      'x2': x2,
      'y2': y2,
      'x1_norm': _num(normalized, const ['x1_norm', 'x1Norm', 'x1n', 'left'],
          x1 == 0 ? 0 : x1 / 640),
      'y1_norm': _num(normalized, const ['y1_norm', 'y1Norm', 'y1n', 'top'],
          y1 == 0 ? 0 : y1 / 640),
      'x2_norm': _num(normalized, const ['x2_norm', 'x2Norm', 'x2n', 'right'],
          x2 == 0 ? 0 : x2 / 640),
      'y2_norm': _num(normalized, const ['y2_norm', 'y2Norm', 'y2n', 'bottom'],
          y2 == 0 ? 0 : y2 / 640),
      'class_': className,
      'class_name': className,
      'confidence': _num(box, const ['confidence', 'conf', 'score']),
    };
  }

  Future<Map<String, dynamic>> _detect(Uint8List image, int receivedAtUs) async {
    // Fast path: avoid awaiting an already-completed Future on every frame.
    YOLO? yolo = _yolo;
    if (yolo == null) {
      await _requireModel();
      yolo = _yolo;
    }
    if (yolo == null) {
      throw StateError("YoloService is not initialized");
    }
    final predictStart = DateTime.now().microsecondsSinceEpoch;
    final result = await yolo.predict(
      image,
      confidenceThreshold: _confidenceThreshold,
      iouThreshold: _iouThreshold,
    );
    final predictEnd = DateTime.now().microsecondsSinceEpoch;
    final raw = result['boxes'] is List && (result['boxes'] as List).isNotEmpty
        ? result['boxes'] as List
        : (result['detections'] as List? ?? const []);
    return {
      'boxes': raw.map(_normalizeBox).toList(),
      'stats': {
        'speed': result['speed'],
        'pre_ms': result['preMs'],
        'inference_ms': result['inferenceMs'],
        'post_ms': result['postMs'],
        'accelerator': result['accelerator'],
        'received_at_us': receivedAtUs,
        'predict_start_us': predictStart,
        'predict_end_us': predictEnd,
      },
    };
  }

  // Control-plane only: inference images never travel through invokeMethod.
  Future<dynamic> _invokeMethod(String name, dynamic args) async {
    final map = args is Map ? Map<String, dynamic>.from(args) : <String, dynamic>{};
    switch (name) {
      case "loadModel":
        await _requireModel();
        return {
          "loaded": _loaded,
          "src": _activeSrc,
          "task": _yolo?.resolvedTask?.name,
        };
      case "switchModel":
        final src = map["src"] as String?;
        if (src == null || src.isEmpty) throw ArgumentError("src is required");
        await _reloadModel(
          src: src,
          task: map["task"] as String?,
          useGpu: map["use_gpu"] as bool?,
        );
        if (!_loaded) {
          throw StateError("Model '$src' failed to load: $_loadError");
        }
        return {
          "loaded": _loaded,
          "src": _activeSrc,
          "task": _yolo?.resolvedTask?.name,
        };
      case "setThresholds":
        final conf = map["confidence_threshold"];
        final iou = map["iou_threshold"];
        final items = map["num_items_threshold"];
        if (conf is num) _confidenceThreshold = conf.toDouble();
        if (iou is num) _iouThreshold = iou.toDouble();
        if (items is num) {
          _numItemsThreshold = items.toInt();
          _yolo?.numItemsThreshold = _numItemsThreshold;
        }
        return {"ok": true};
      case "getModelInfo":
        return {
          "loaded": _loaded,
          "src": _activeSrc,
          "task": _yolo?.resolvedTask?.name,
          "error": _loadError,
          "confidence_threshold": _confidenceThreshold,
          "iou_threshold": _iouThreshold,
          "num_items_threshold": _numItemsThreshold,
        };
      default:
        throw Exception("Method $name is not implemented");
    }
  }

  // Dedicated DataChannel: the only inference image transport.
  // Python -> Dart: [request id: 4 bytes][JPEG/PNG]; Dart -> Python: [same id][JSON]
  // A new frame supersedes any queued frame so inference never falls behind.
  Future<void> _onFrame(Uint8List packet) async {
    if (packet.length < 4) return;
    _pendingPacket = Uint8List.fromList(packet); // own it: buffer may be reused
    _pendingAtUs = DateTime.now().microsecondsSinceEpoch;
    if (_processing) return;
    _processing = true;
    try {
      while (_pendingPacket != null) {
        final frame = _pendingPacket!;
        final frameAtUs = _pendingAtUs;
        _pendingPacket = null;
        Map<String, dynamic> reply;
        try {
          reply = await _detect(Uint8List.sublistView(frame, 4), frameAtUs);
        } catch (e) {
          reply = {"error": "$e"};
        }
        final builder = BytesBuilder(copy: false)
          ..add(Uint8List.sublistView(frame, 0, 4))
          ..add(utf8.encode(jsonEncode(reply)));
        _frames?.send(builder.takeBytes());
      }
    } finally {
      _processing = false;
    }
  }
}

class Extension extends FletExtension {
  @override
  FletService? createService(Control control) {
    switch (control.type) {
      case "YoloService": // must match @ft.control("YoloService") in Python
        return YoloService(control: control);
      default:
        return null;
    }
  }
}

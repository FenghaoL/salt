"""Strict TFRecord framing + dynamic official Example protobuf schema, without TF."""
import struct
import google_crc32c
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory


def _example_class():
    f = descriptor_pb2.FileDescriptorProto(name="salt_example.proto", package="salt_tf", syntax="proto3")
    for name, typ in [("BytesList", 12), ("FloatList", 2), ("Int64List", 3)]:
        m = f.message_type.add(name=name)
        m.field.add(name="value", number=1, type=typ, label=3)
    m = f.message_type.add(name="Feature")
    m.oneof_decl.add(name="kind")
    for i, (name, typ) in enumerate([("bytes_list", "BytesList"), ("float_list", "FloatList"), ("int64_list", "Int64List")], 1):
        m.field.add(name=name, number=i, type=11, type_name=".salt_tf."+typ, label=1, oneof_index=0)
    m = f.message_type.add(name="Features")
    entry = m.nested_type.add(name="FeatureEntry")
    entry.options.map_entry = True
    entry.field.add(name="key", number=1, type=9, label=1)
    entry.field.add(name="value", number=2, type=11, type_name=".salt_tf.Feature", label=1)
    m.field.add(name="feature", number=1, type=11, type_name=".salt_tf.Features.FeatureEntry", label=3)
    m = f.message_type.add(name="Example")
    m.field.add(name="features", number=1, type=11, type_name=".salt_tf.Features", label=1)
    pool = descriptor_pool.DescriptorPool()
    pool.Add(f)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("salt_tf.Example"))


Example = _example_class()


def masked_crc(data):
    crc = google_crc32c.value(data)
    return (((crc >> 15) | (crc << 17)) + 0xa282ead8) & 0xffffffff


def records(path):
    with open(path, "rb") as f:
        while header := f.read(12):
            if len(header) != 12:
                raise ValueError(f"Truncated TFRecord header: {path}")
            length, crc = struct.unpack("<QI", header)
            if masked_crc(header[:8]) != crc:
                raise ValueError("TFRecord length CRC mismatch")
            data, trailer = f.read(length), f.read(4)
            if len(data) != length or len(trailer) != 4:
                raise ValueError(f"Truncated TFRecord payload: {path}")
            if masked_crc(data) != struct.unpack("<I", trailer)[0]:
                raise ValueError("TFRecord data CRC mismatch")
            ex = Example.FromString(data)
            yield {k: list(getattr(v, v.WhichOneof("kind")).value) for k, v in ex.features.feature.items()}

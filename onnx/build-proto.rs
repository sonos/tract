fn main() {
    let _ = std::fs::create_dir_all("src/prost");
    std::env::set_var("PROTOC", protobuf_src::protoc());
    prost_build::Config::new()
        .out_dir("src/prost")
        .bytes([".onnx.TensorProto.raw_data"])
        .compile_protos(&["protos/onnx/onnx.proto3"], &["protos/"])
        .unwrap();
}

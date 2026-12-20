#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() {
    let code = kallima_cli::run_from_env().await;
    if code != 0 {
        std::process::exit(code);
    }
}

{ pkgs, ... }: {
  channel = "stable-24.05";
  packages = [ pkgs.python3 pkgs.pip pkgs.git ];
  idx = {
    extensions = [ "ms-python.python" ];
    workspace = {
      onCreate = {
        pip-install = "pip install -r requirements.txt";
      };
    };
    previews = {
      enable = true;
      previews = {
        web = {
          command = ["python" "-u" "app.py"];
          manager = "web";
        };
      };
    };
  };
}
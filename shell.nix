{
  pkgs ? import <nixpkgs> { },
}:
pkgs.mkShell {
  buildInputs = with pkgs; [ uv ];
  shellHook = ''
    export LD_LIBRARY_PATH="${
      pkgs.lib.makeLibraryPath (
        with pkgs;
        [
          cairo
          wayland
          libxkbcommon
          glfw3
        ]
      )
    }:$LD_LIBRARY_PATH"
  '';
}

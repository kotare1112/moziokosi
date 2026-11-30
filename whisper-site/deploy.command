#!/bin/zsh -l
cd "$(dirname "$0")"
npx wrangler deploy
echo
echo "完了したらこのウィンドウを閉じてOK"

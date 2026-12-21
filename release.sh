#!/bin/bash

set -e

git pull # make sure we are in sync
git push

which tomato || cargo install tomato-toml

CRATE_PATH=$1
VERSION=$2
. ./.all_crates.sh

if [ -z "$VERSION" ]
then
    echo "Usage: $0 <crate> <version>"
    echo crates order is: $ALL_CRATES_PATH
    exit 1
fi

if ! echo "$VERSION" | grep -qE '^[0-9]+\.[0-9]+\.[0-9]+([.-][A-Za-z0-9.-]+)?$'
then
    echo "Refusing version '$VERSION': must look like 0.23.0 or 0.23.0-pre (no leading 'v')." >&2
    exit 1
fi

set -ex

if [ "$CRATE_PATH" = "all" ]
then
    CRATES=$ALL_CRATES_PATH
else
    CRATES=$CRATE_PATH
fi

for c in $CRATES
do
    crate=$(tomato get package.name $c/Cargo.toml)
    tomato set package.version $VERSION $c/Cargo.toml
    ./.change_crate_dep.sh $crate $VERSION
done

cargo update --workspace

if ! git diff --quiet HEAD
then
    git -c user.name="tract-ci" -c user.email="tract-ci@users.noreply.github.com" commit -m "release $VERSION" .
    git push
fi

for c in $CRATES
do
    crate=$(tomato get package.name $c/Cargo.toml)
    if [ "$crate" = "tract-metal" -o "$crate" = 'tract-cuda' ]
    then
        cargo publish -q --no-verify -p $crate
    else
        cargo publish -q -p $crate
    fi

    if [ "$c" = "cli" ]
    then
        git tag -f v"$VERSION"
        git push -f origin "v$VERSION"
    fi
done

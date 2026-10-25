# rpc-gate.keygen.input.ps1 - make the shared rpc-gate key on the ROG and
# lock the file to this account. The big PC pulls a copy over SSH; the key
# never goes through chat or the scripts folder. Refuses to overwrite.
$key = "$env:USERPROFILE\.rpc-gate\key"
py -3.10 "$PSScriptRoot\rpc-gate.py" keygen --key $key *>&1 | Tee-Object "$PSScriptRoot\rpc-gate.keygen.output.log" -Append
icacls $key /inheritance:r /grant:r "${env:USERNAME}:(R,W)" *>&1 | Tee-Object "$PSScriptRoot\rpc-gate.keygen.output.log" -Append

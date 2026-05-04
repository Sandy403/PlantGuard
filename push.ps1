Write-Output "dckr_pat_E8HEtH-nxGJ4kjx1yHPf0M6uvk8" | docker login -u nightfury192 --password-stdin
docker push nightfury192/plant-disease-backend:v1.0
docker push nightfury192/plant-disease-frontend:v1.0

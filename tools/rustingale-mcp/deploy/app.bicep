// The container app and the file share that keeps daily usage counts. Deployed by azure.sh.

param location string = resourceGroup().location
param environmentName string
param appName string
param image string
param revisionSuffix string

@secure()
param gatewaySecret string

@description('JSON list managed by keys.sh. Holds hashes, not keys.')
@secure()
param apiKeys string

resource environment 'Microsoft.App/managedEnvironments@2024-03-01' existing = {
  name: environmentName
}

var host = '${appName}.${environment.properties.defaultDomain}'

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: 'rustingale${uniqueString(resourceGroup().id)}'
  location: location
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
    allowBlobPublicAccess: false
  }

  resource files 'fileServices' = {
    name: 'default'

    resource usage 'shares' = {
      name: 'usage'
      properties: { shareQuota: 1 }
    }
  }
}

resource usageStorage 'Microsoft.App/managedEnvironments/storages@2024-03-01' = {
  parent: environment
  name: 'usage'
  properties: {
    azureFile: {
      accountName: storage.name
      accountKey: storage.listKeys().keys[0].value
      shareName: storage::files::usage.name
      accessMode: 'ReadWrite'
    }
  }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: location
  properties: {
    environmentId: environment.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8080
      }
      secrets: [
        { name: 'gateway-secret', value: gatewaySecret }
        { name: 'api-keys', value: apiKeys }
      ]
    }
    template: {
      // A new suffix starts a new revision, so changed secrets take effect.
      revisionSuffix: revisionSuffix
      // One replica at most: cached curves and usage counts are held by a single server. It also
      // caps what the app can cost.
      scale: { minReplicas: 0, maxReplicas: 1 }
      containers: [
        {
          name: appName
          image: image
          resources: { cpu: json('0.5'), memory: '1Gi' }
          env: [
            { name: 'RUST_LOG', value: 'info' }
            { name: 'MCP_MAX_CONCURRENT_JOBS', value: '2' }
            { name: 'MCP_RATE_LIMIT_RPM', value: '120' }
            { name: 'MCP_ALLOWED_HOSTS', value: host }
            { name: 'MCP_PUBLIC_BASE_URL', value: 'https://${host}' }
            { name: 'MCP_USAGE_FILE', value: '/data/usage.json' }
            { name: 'MCP_GATEWAY_SECRET', secretRef: 'gateway-secret' }
            { name: 'MCP_API_KEYS', secretRef: 'api-keys' }
          ]
          volumeMounts: [{ volumeName: 'usage', mountPath: '/data' }]
        }
      ]
      volumes: [
        {
          name: 'usage'
          storageType: 'AzureFile'
          storageName: usageStorage.name
          // 65532 is the user the container runs as.
          mountOptions: 'uid=65532,gid=65532,dir_mode=0700,file_mode=0600'
        }
      ]
    }
  }
}

output host string = host
